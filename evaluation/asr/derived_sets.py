"""Derived Urdu-English switching evaluation sets built from published FLEURS clips.

Each derived clip joins one Urdu and one English utterance from the SAME published split,
separated by a short silence, with the two published transcripts joined in spoken order.
This creates inter-sentential language switches with exact references. It is synthetic:
it does not contain intra-sentential code-switching or conversational speech, and it is
used only for evaluation (never training) so no split leakage is introduced.
"""
import argparse
import hashlib
import json
import random
import wave

import numpy as np

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest

SOURCE = "derived/fleurs-codeswitch-concat-v1"
MAX_SAMPLES = 30 * 16000


def _read(path):
    with wave.open(str(path), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected 16 kHz mono PCM16")
        return np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2")


def pair_rows(rows, split, seed=42, gap_samples=4800):
    """Deterministically pair every Urdu clip with an English clip of the same split."""
    urdu = sorted((r for r in rows if r["split"] == split and r["language_group"] == "ur"), key=lambda r: r["utterance_id"])
    english = sorted((r for r in rows if r["split"] == split and r["language_group"] == "en"), key=lambda r: r["utterance_id"])
    if not urdu or not english:
        raise ValueError("Split needs both Urdu and English clips")
    rng = random.Random(f"{seed}:{split}")
    pool = english[:]
    rng.shuffle(pool)
    usage = {r["utterance_id"]: 0 for r in english}
    pairs = []
    for index, ur in enumerate(urdu):
        budget = MAX_SAMPLES - gap_samples - round(ur["duration_s"]*16000)
        fitting = [r for r in pool if round(r["duration_s"]*16000) <= budget]
        if not fitting:
            continue
        least = min(usage[r["utterance_id"]] for r in fitting)
        choice = next(r for r in fitting if usage[r["utterance_id"]] == least)
        usage[choice["utterance_id"]] += 1
        pairs.append((ur, choice) if index % 2 == 0 else (choice, ur))
    return pairs


def build(manifest, split, output, seed=42, gap_ms=300):
    rows = load_manifest(manifest)
    if output.exists():
        raise FileExistsError(output)
    if not output.is_relative_to(ROOT/"data"):
        raise ValueError("Derived audio belongs under ignored data/")
    gap = round(16000*gap_ms/1000)
    pairs = pair_rows(rows, split, seed, gap)
    output.mkdir(parents=True)
    records = []
    for number, (first, second) in enumerate(pairs):
        audio = np.concatenate([_read(project_path(first["audio_path"])), np.zeros(gap, dtype="<i2"), _read(project_path(second["audio_path"]))])
        if len(audio) > MAX_SAMPLES:
            raise ValueError("Derived clip exceeds 30 seconds")
        name = hashlib.sha256(f"{first['utterance_id']}|{second['utterance_id']}".encode()).hexdigest()[:16]
        path = output/f"{name}.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            handle.writeframes(audio.astype("<i2").tobytes())
        order = f"{first['language_group']}-{second['language_group']}"
        records.append(dict(utterance_id=f"cs-{split}-{number:04d}", source_dataset=SOURCE, split=split,
            language_group="mixed", label_language=None, condition="codeswitch_concat", switch_order=order,
            transcript=first["transcript"]+" "+second["transcript"],
            parent_utterance_ids=[first["utterance_id"], second["utterance_id"]],
            prompt_id=f"{first['prompt_id']}+{second['prompt_id']}", gap_ms=gap_ms,
            audio_path=path.relative_to(ROOT).as_posix(), audio_sha256=digest(path),
            sample_rate=16000, duration_s=len(audio)/16000, speaker_id=None, reviewed=False,
            review_status="derived_from_upstream_published", license="CC-BY-4.0 (derived from FLEURS)"))
    target = output/"manifest.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records), encoding="utf-8")
    provenance = dict(source_manifest=str(manifest.relative_to(ROOT).as_posix()), source_manifest_sha256=digest(manifest),
                      split=split, seed=seed, gap_ms=gap_ms, clips=len(records),
                      orders={o: sum(r["switch_order"] == o for r in records) for o in ("ur-en", "en-ur")},
                      hours=sum(r["duration_s"] for r in records)/3600, manifest_sha256=digest(target),
                      note="Synthetic inter-sentential switching for evaluation only")
    (output/"provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    load_any_manifest(target)
    return provenance


def validate_derived(rows, frozen):
    by_id = {r["utterance_id"]: r for r in frozen}
    seen = set()
    for row in rows:
        if row.get("source_dataset") != SOURCE or row.get("language_group") != "mixed":
            raise ValueError("Unknown derived row")
        if row["utterance_id"] in seen:
            raise ValueError("Duplicate derived utterance ID")
        seen.add(row["utterance_id"])
        parents = [by_id.get(p) for p in row["parent_utterance_ids"]]
        if len(parents) != 2 or None in parents or {p["split"] for p in parents} != {row["split"]}:
            raise ValueError("Derived clip parents must exist in the same frozen split")
        if {p["language_group"] for p in parents} != {"ur", "en"}:
            raise ValueError("Derived clip must join one Urdu and one English utterance")
        if row["transcript"] != parents[0]["transcript"]+" "+parents[1]["transcript"]:
            raise ValueError("Derived reference must be the joined published transcripts")
        path = project_path(row["audio_path"])
        if digest(path) != row["audio_sha256"]:
            raise ValueError("Derived audio checksum mismatch")
        with wave.open(str(path), "rb") as handle:
            if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate()) != (1, 2, 16000):
                raise ValueError("Expected 16 kHz mono PCM16")
            duration = handle.getnframes()/16000
        if not 0 < duration <= 30 or abs(duration-row["duration_s"]) > 0.02:
            raise ValueError("Derived duration mismatch")
    return rows


def load_any_manifest(path, frozen_manifest="data/public/fleurs/pcm16-v1/manifest.jsonl"):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if rows and all(r.get("source_dataset") == SOURCE for r in rows):
        return validate_derived(rows, load_manifest(project_path(frozen_manifest)))
    if any(r.get("source_dataset") == SOURCE for r in rows):
        raise ValueError("Do not mix derived and original rows in one manifest")
    return load_manifest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/public/fleurs/pcm16-v1/manifest.jsonl")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gap-ms", type=int, default=300)
    args = parser.parse_args()
    print(json.dumps(build(project_path(args.manifest), args.split, project_path(args.output), args.seed, args.gap_ms), indent=2))


if __name__ == "__main__":
    main()
