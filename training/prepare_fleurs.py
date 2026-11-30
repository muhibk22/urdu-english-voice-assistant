"""Create verified PCM16 copies and provenance-aware FLEURS manifests."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import wave

import numpy as np
import soundfile as sf

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest
from .fleurs_source import DATA, REVISION, reference_records

POLICY = "pcm16-round-nearest-even-unity-gain-no-dither-v1"


def quantize_pcm16(audio):
    if not np.isfinite(audio).all():
        raise ValueError("Non-finite input audio")
    lower, upper = -1.0, 32767/32768
    saturated = int(np.count_nonzero((audio < lower) | (audio > upper)))
    bounded = np.clip(audio, lower, upper)
    pcm = np.rint(bounded*32768).astype("<i2")
    error = float(np.max(np.abs(pcm.astype(np.float64)/32768-bounded))) if len(pcm) else 0.0
    if error > 1/65536+1e-12:
        raise ValueError("PCM16 quantization error exceeds half an LSB")
    return pcm, saturated, error


def convert_clip(item, output, references):
    language, split = item["language"], item["split"]
    source = project_path(item["audio_path"])
    key = (language, split, source.name)
    if key not in references or source != (DATA/f"audio/{language}/{split}"/source.name).resolve():
        raise ValueError("Clip index points outside the pinned source audio")
    reference = references[key]
    if item["source_revision"] != REVISION or item["raw_transcription"] != reference["transcript"] or item["upstream_sentence_id"] != reference["sentence_id"]:
        raise ValueError("Source index disagrees with published reference")
    original_hash = digest(source)
    audio, rate = sf.read(source, dtype="float64", always_2d=True)
    if rate != 16000 or audio.shape[1] != 1 or len(audio) != reference["num_samples"] or not len(audio):
        raise ValueError("Unexpected source audio shape/sample rate")
    pcm, saturated, error = quantize_pcm16(audio[:, 0])
    target = output/f"audio/{language}/{split}"/source.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    temporary = target.with_suffix(".tmp")
    with wave.open(str(temporary), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(pcm.tobytes())
    with wave.open(str(temporary), "rb") as handle:
        if (handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes()) != (1, 2, 16000, len(pcm)):
            raise ValueError("PCM16 output header verification failed")
        if handle.readframes(len(pcm)) != pcm.tobytes():
            raise ValueError("PCM16 sample round-trip failed")
    temporary.replace(target)
    if digest(source) != original_hash:
        raise ValueError("Source recording changed during conversion")
    lang = "ur" if language == "ur_pk" else "en"
    row = dict(utterance_id=f"fleurs-{language}-{split}-{source.stem}", speaker_id=None,
        recording_session_id=None, consent_record_id=None, prompt_id="fleurs-sentence-"+reference["sentence_id"],
        audio_path=target.relative_to(ROOT).as_posix(), audio_sha256=digest(target),
        transcript=reference["transcript"], language_group=lang, label_language=lang, split=split,
        condition="original", reviewed=False, review_status="upstream_published", transcript_origin="upstream_raw",
        sample_rate=16000, duration_s=len(pcm)/16000, source_dataset="google/fleurs", source_revision=REVISION,
        source_language=language, source_split=split, source_filename=source.name,
        source_sentence_id=reference["sentence_id"], source_audio_sha256=original_hash,
        source_audio_path=source.relative_to(ROOT).as_posix(), split_policy="published_upstream", license="CC-BY-4.0",
        conversion_policy=POLICY, samples_saturated=saturated, max_bounded_quantization_error=error)
    return row


def select_eligible(rows):
    exclusions, eligible = [], []
    for row in rows:
        if row["duration_s"] > 30:
            exclusions.append(dict(utterance_id=row["utterance_id"], reason="duration_over_30_seconds", duration_s=row["duration_s"], split=row["split"]))
        else:
            eligible.append(row)
    priority = {"test": 0, "dev": 1, "train": 2}
    hashes, retained = {}, set()
    for row in sorted(eligible, key=lambda r: (priority[r["split"]], r["utterance_id"])):
        checksum = row["audio_sha256"]
        if checksum in hashes:
            exclusions.append(dict(utterance_id=row["utterance_id"], reason="duplicate_pcm_audio", split=row["split"], retained_utterance_id=hashes[checksum]))
        else:
            hashes[checksum] = row["utterance_id"]
            retained.add(row["utterance_id"])
    return [r for r in eligible if r["utterance_id"] in retained], exclusions


def write_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/public/fleurs/pcm16-v1")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = project_path(args.output)
    if not output.is_relative_to(DATA.resolve()) or output == DATA.resolve() or any(output.is_relative_to(DATA/p) for p in ("source", "audio")):
        parser.error("Use a new working directory within data/public/fleurs, outside source/ and audio/")
    references = reference_records()
    index = DATA/"clip_index.jsonl"
    items = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
    keys = {(r["language"], r["split"], Path(r["audio_path"]).name) for r in items}
    if len(keys) != len(items) or keys != set(references):
        raise ValueError("Clip index does not cover each published source record exactly once")
    output.mkdir(parents=True, exist_ok=False)
    status_file = output/"preparation.json"
    status = dict(status="converting", source_revision=REVISION, source_index_sha256=digest(index), converted=0)
    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
    converted = []
    start = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 8))) as pool:
            for row in pool.map(lambda item: convert_clip(item, output, references), items):
                converted.append(row)
                if len(converted) % 250 == 0:
                    status["converted"] = len(converted)
                    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
                    print(f"Converted and verified {len(converted)}/{len(items)} clips", flush=True)
        eligible, exclusions = select_eligible(converted)
        write_jsonl(output/"conversion_index.jsonl", converted)
        write_jsonl(output/"excluded.jsonl", exclusions)
        manifests = {"manifest.jsonl": eligible}
        for split in ("train", "dev", "test"):
            manifests[f"{split}.jsonl"] = [r for r in eligible if r["split"] == split]
            for language in ("ur", "en"):
                manifests[f"{language}-{split}.jsonl"] = [r for r in eligible if r["split"] == split and r["language_group"] == language]
        for name, rows in manifests.items():
            write_jsonl(output/name, rows)
        status["status"] = "validating_manifest"
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        validated = load_manifest(output/"manifest.jsonl")
        counts = {}
        for language in ("ur", "en"):
            for split in ("train", "dev", "test"):
                subset = [r for r in eligible if r["language_group"] == language and r["split"] == split]
                counts[f"{language}/{split}"] = dict(clips=len(subset), hours=sum(r["duration_s"] for r in subset)/3600)
        report = dict(status="complete", date="2026-11-30", source_revision=REVISION,
            source_index_sha256=digest(index), converted_clips=len(converted), eligible_clips=len(eligible),
            counts=counts, eligible_hours=sum(r["duration_s"] for r in eligible)/3600,
            excluded_reasons=dict(Counter(r["reason"] for r in exclusions)),
            all_original_audio_hashes_unchanged=True, all_pcm16_roundtrips_passed=True,
            validated_manifest_rows=len(validated), max_eligible_duration_s=max(r["duration_s"] for r in eligible),
            samples_saturated=sum(r["samples_saturated"] for r in converted),
            max_bounded_quantization_error=max(r["max_bounded_quantization_error"] for r in converted),
            conversion_policy=POLICY, sample_rate=16000, channels=1, sample_width_bytes=2,
            long_clip_policy="Exclude from model manifests; retain original and full converted audio; no transcript-breaking truncation",
            duplicate_policy="Retain test before dev before train; deterministic ID tie-break; log all exclusions",
            transcript_policy="Use exact upstream raw reference; published source verified, not locally listened/reviewed",
            split_policy="Preserve published FLEURS splits; no invented speaker/session IDs; train/dev speaker independence not locally verifiable",
            manifest_sha256={name: digest(output/name) for name in manifests},
            preparation_script_sha256=digest(Path(__file__)), elapsed_seconds=time.perf_counter()-start,
            output_directory=output.relative_to(ROOT).as_posix(), training_started=False)
        status_file.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        (ROOT/"reports/data/FLEURS_PREPARATION_SUMMARY.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    except Exception as exc:
        status.update(status="failed", converted=len(converted), error=str(exc))
        status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
        raise


if __name__ == "__main__":
    main()
