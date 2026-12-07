"""Objective speech-clarity proxy: transcribe the rendered TTS stimuli with Whisper and score CER/WER.

A lower error means the synthetic speech is easier for a recogniser to understand. This is an
automatic intelligibility proxy (ASR round trip), not a human listening score. Human ratings
(score_tts.py) remain the reference measure for naturalness and pronunciation.
"""
import argparse
import csv
from collections import defaultdict
import json
import time
import wave

import numpy as np

from common.paths import project_path
from evaluation.normalize_text import normalize


def read_resampled(path):
    with wave.open(str(path), "rb") as handle:
        rate = handle.getframerate()
        audio = np.frombuffer(handle.readframes(handle.getnframes()), dtype="<i2").astype(np.float32)/32768
    if rate == 16000:
        return audio
    target = np.arange(0, len(audio)/rate, 1/16000)
    return np.interp(target, np.arange(len(audio))/rate, audio).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stimuli", default="reports/raw/tts/tts-stimuli-001")
    parser.add_argument("--model", action="append", required=True, help="name=project-local CT2 directory")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import jiwer
    from faster_whisper import WhisperModel
    folder = project_path(args.stimuli)
    stimuli = list(csv.DictReader((folder/"listener_ratings.csv").open(encoding="utf-8-sig", newline="")))
    report = dict(stimuli=args.stimuli, note=__doc__.strip().splitlines()[0], models={})
    for item in args.model:
        name, directory = item.split("=", 1)
        model = WhisperModel(str(project_path(directory)), device="cpu", compute_type="int8", cpu_threads=4)
        rows = []
        for stimulus in stimuli:
            audio = read_resampled(folder/f"{stimulus['stimulus_id']}.wav")
            hint = "en" if stimulus["language"] == "en" else "ur"
            started = time.perf_counter()
            segments, _ = model.transcribe(audio, language=hint, task="transcribe", beam_size=1,
                                           condition_on_previous_text=False, temperature=0.0)
            text = " ".join(s.text.strip() for s in segments).strip()
            rows.append(dict(stimulus_id=stimulus["stimulus_id"], language=stimulus["language"], reference=stimulus["text"],
                             hypothesis=text, decode_seconds=time.perf_counter()-started))
        groups = defaultdict(list)
        for row in rows:
            groups[row["language"]].append(row)
            groups["all"].append(row)
        summary = {}
        for key, values in groups.items():
            refs = [normalize(r["reference"]) for r in values]
            hyps = [normalize(r["hypothesis"]) for r in values]
            summary[key] = dict(stimuli=len(values), wer=jiwer.wer(refs, hyps), cer=jiwer.cer(refs, hyps))
        report["models"][name] = dict(directory=directory, summary=summary, rows=rows)
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: v["summary"] for k, v in report["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
