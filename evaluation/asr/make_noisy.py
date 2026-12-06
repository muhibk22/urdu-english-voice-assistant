import argparse
import hashlib
import json
import wave

import numpy as np

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import NOISE_SNR_DB, load_manifest


def read_audio(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Noise and speech must be mono PCM16 at 16kHz")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)/32768


def main():
    parser = argparse.ArgumentParser(description="Freeze held-out noise variants at 20/10/5dB")
    parser.add_argument("--manifest", required=True, help="Combined train/dev/test manifest")
    parser.add_argument("--noise", required=True, help="Dedicated licensed held-out noise recording")
    parser.add_argument("--training-noise", required=True, help="Training noise file; reject reuse")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    noise_path, train_noise = project_path(args.noise), project_path(args.training_noise)
    noise_hash = digest(noise_path)
    if noise_hash == digest(train_noise):
        parser.error("Held-out noise must differ from training noise")
    noise = read_audio(noise_path)
    if not len(noise) or np.mean(noise**2) <= 1e-12:
        parser.error("Noise is empty or silent")
    rows = load_manifest(project_path(args.manifest))
    if noise_hash in {r["audio_sha256"] for r in rows if r["split"] == "train"}:
        parser.error("Held-out noise overlaps training audio")
    output = project_path(args.output)
    if not output.is_relative_to(ROOT/"data"):
        parser.error("Output belongs under data/")
    output.mkdir(parents=True, exist_ok=False)
    changed = []
    for row in rows:
        if row["split"] != "test" or row["language_group"] == "non_speech":
            continue
        changed.append(row)
        audio = read_audio(project_path(row["audio_path"]))
        # Deterministic per-utterance offset: identical variants for every model, spread over the noise file.
        offset = int.from_bytes(hashlib.sha256(row["utterance_id"].encode()).digest()[:8], "little") % len(noise)
        tiled = noise[(offset + np.arange(len(audio))) % len(noise)]
        if np.mean(audio**2) <= 1e-12:
            raise ValueError("Speech clip is silent")
        for snr in NOISE_SNR_DB:
            altered = audio+tiled*np.sqrt(np.mean(audio**2)/(10**(snr/10)*np.mean(tiled**2)))
            peak = np.max(np.abs(altered))
            if peak > 0.99:
                altered *= 0.99/peak
            name = hashlib.sha256(row["utterance_id"].encode()).hexdigest()[:16]
            path = output/f"{name}-{snr}db.wav"
            with wave.open(str(path), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                wav.writeframes((altered*32767).astype("<i2").tobytes())
            changed.append({**row, "utterance_id": row["utterance_id"]+f"-{snr}db", "parent_utterance_id": row["utterance_id"],
                "audio_path": path.relative_to(ROOT).as_posix(), "audio_sha256": digest(path), "condition": f"noise_{snr}db",
                "evaluation_variant": True, "noise_sha256": noise_hash, "noise_offset_samples": offset})
    if not changed:
        raise ValueError("No test speech clips")
    target = output/"manifest.jsonl"
    target.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in changed), encoding="utf-8")
    load_manifest(target)
    print(target)


if __name__ == "__main__":
    main()
