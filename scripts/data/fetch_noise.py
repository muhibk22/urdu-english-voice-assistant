"""Download DEMAND environmental noise and build disjoint training and held-out noise files.

DEMAND (Thiemann, Ito, Vincent, 2013), Zenodo record 1227121, 16 kHz versions. The Zenodo page lists
CC BY 4.0 in its rights field and CC BY-SA 3.0 in its description; both require attribution.
Training and held-out noise use DIFFERENT recording environments, so the noisy test measures
robustness to unseen noise rather than memorised noise.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.request
import wave
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
URL = "https://zenodo.org/records/1227121/files/{name}_16k.zip?download=1"
TRAIN = ("DKITCHEN", "OOFFICE", "PCAFETER", "NPARK")
TEST = ("SPSQUARE", "TBUS", "OMEETING")


def download(name, folder):
    target = folder/f"{name}_16k.zip"
    if target.exists() and zipfile.is_zipfile(target):
        return target
    partial = target.with_suffix(".part")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(name=name), timeout=120) as response, partial.open("wb") as handle:
                while chunk := response.read(1 << 20):
                    handle.write(chunk)
            if not zipfile.is_zipfile(partial):
                raise ValueError("Downloaded file is not a zip archive")
            partial.replace(target)
            return target
        except Exception as exc:  # retry transient network failures
            print(f"{name}: attempt {attempt+1} failed ({exc}); retrying", flush=True)
            time.sleep(10*(attempt+1))
    raise RuntimeError(f"Could not download {name}")


def channel_one(archive):
    with zipfile.ZipFile(archive) as handle:
        names = [n for n in handle.namelist() if n.lower().endswith("ch01.wav")]
        if len(names) != 1:
            raise ValueError(f"Expected one ch01.wav in {archive.name}")
        data = handle.read(names[0])
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getframerate() != 16000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise wave.Error("not PCM16 mono 16 kHz")
            return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)/32768
    except wave.Error:
        import soundfile
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32")
        if rate != 16000:
            raise ValueError("Expected 16 kHz DEMAND audio")
        return audio if audio.ndim == 1 else audio[:, 0]


def build(names, folder, target):
    parts, sources = [], []
    for name in names:
        archive = download(name, folder)
        audio = channel_one(archive)
        rms = float(np.sqrt(np.mean(audio**2)))
        if rms <= 1e-6:
            raise ValueError(f"{name} channel is silent")
        parts.append(audio*(0.05/rms))  # equal loudness per environment; SNR is set later per clip
        sources.append(dict(environment=name, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                            seconds=len(audio)/16000, channel="ch01"))
    audio = np.concatenate(parts)
    audio *= min(1.0, 0.95/float(np.max(np.abs(audio))))
    with wave.open(str(target), "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes((audio*32767).astype("<i2").tobytes())
    return dict(file=target.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                seconds=len(audio)/16000, sources=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/noise")
    args = parser.parse_args()
    output = ROOT/args.output
    cache = output/"demand-zips"
    cache.mkdir(parents=True, exist_ok=True)
    train, test = output/"train-demand.wav", output/"test-demand.wav"
    if train.exists() and test.exists():
        print("Noise files already exist")
        return
    if set(TRAIN) & set(TEST):
        raise ValueError("Training and held-out environments must differ")
    report = dict(dataset="DEMAND (Zenodo 1227121, 16 kHz)", citation="J. Thiemann, N. Ito, E. Vincent, DEMAND: Diverse Environments Multichannel Acoustic Noise Database, 2013",
                  license_note="Zenodo rights field: CC BY 4.0; description: CC BY-SA 3.0. Attribute in the report.",
                  train=build(TRAIN, cache, train), test=build(TEST, cache, test))
    if report["train"]["sha256"] == report["test"]["sha256"]:
        raise ValueError("Noise files must differ")
    (output/"provenance.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
