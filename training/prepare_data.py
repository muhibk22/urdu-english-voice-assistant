import argparse
import hashlib
import json
import wave

import numpy as np

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest
from .augment import MAX_CLIP_SAMPLES, augment


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16kHz mono PCM16")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)/32768


def main():
    parser = argparse.ArgumentParser(description="Prepare budget-matched A2 manifest; dev/test remain unchanged")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, help="New directory below data/")
    parser.add_argument("--noise", help="Optional licensed training-only 16kHz PCM16 WAV")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, destination = project_path(args.manifest), project_path(args.output)
    if not destination.is_relative_to(ROOT/"data"):
        parser.error("Augmented recordings belong below ignored data/")
    rows = load_manifest(source)
    noise_path = project_path(args.noise) if args.noise else None
    noise = read_wav(noise_path) if noise_path else None
    if noise_path and digest(noise_path) in {r["audio_sha256"] for r in rows if r["split"] != "train"}:
        raise ValueError("Noise source overlaps held-out audio")
    destination.mkdir(parents=True, exist_ok=False)
    changed_rows = []
    duration_adjusted_rows = 0
    for row in rows:
        if row["split"] != "train" or row["language_group"] == "non_speech":
            changed_rows.append(row)
            continue
        seed = int.from_bytes(hashlib.sha256(f"{args.seed}:{row['utterance_id']}".encode()).digest()[:8], "little")
        audio, params = augment(read_wav(project_path(row["audio_path"])), np.random.default_rng(seed), noise)
        if len(audio) > MAX_CLIP_SAMPLES:
            raise ValueError(f"Augmented audio exceeds 30 seconds: {row['utterance_id']}")
        duration_adjusted_rows += "requested_stretch_rate" in params
        name = hashlib.sha256(row["utterance_id"].encode()).hexdigest()[:16]
        path = destination/f"{name}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes((audio.clip(-1, 1)*32767).astype("<i2").tobytes())
        changed_rows.append({**row, "utterance_id": row["utterance_id"]+"-a2", "parent_utterance_id": row["utterance_id"],
            "audio_path": path.relative_to(ROOT).as_posix(), "audio_sha256": digest(path), "duration_s": len(audio)/16000,
            "condition": "training_augmented", "augmentation": params})
    target = destination/"manifest.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in changed_rows), encoding="utf-8")
    (destination/"provenance.json").write_text(json.dumps(dict(seed=args.seed, source_sha256=digest(source),
        noise_sha256=digest(noise_path) if noise_path else None, rows=len(rows),
        duration_adjusted_rows=duration_adjusted_rows, note="One output per input; held-out rows unchanged"), indent=2), encoding="utf-8")
    load_manifest(target)
    print(target)


if __name__ == "__main__":
    main()
