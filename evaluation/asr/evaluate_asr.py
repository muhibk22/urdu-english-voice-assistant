"""Validate a reviewed WAV manifest and evaluate sequential faster-whisper ASR."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time
import wave

from common.paths import ROOT, digest, project_path
from evaluation.normalize_text import VERSION, normalize

NOISE_SNR_DB = (20, 10, 5)


def load_manifest(path):
    rows, ids, hashes, speakers, recordings = [], set(), set(), {}, {}
    public_references = None
    public_prompts = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        public = row.get("source_dataset") == "google/fleurs"
        if public:
            from training.fleurs_source import reference_records, validate_public_row
            if public_references is None:
                public_references = reference_records()
            public_reference = validate_public_row(row, public_references)
            previous = public_prompts.setdefault(row["prompt_id"], row["split"])
            if previous != row["split"]:
                raise ValueError("FLEURS sentence split leakage")
        fields = ("utterance_id", "prompt_id", "audio_path", "language_group", "split", "condition", "audio_sha256")
        if not public:
            fields += ("speaker_id", "recording_session_id", "consent_record_id")
        for key in fields:
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Line {number}: missing/non-string {key}")
        if not isinstance(row.get("transcript"), str) or (not public and row.get("reviewed") is not True):
            raise ValueError(f"Line {number}: requires transcript and reviewed=true")
        if row["language_group"] not in {"ur", "en", "mixed", "non_speech"}:
            raise ValueError(f"Line {number}: invalid language_group")
        if row["split"] not in {"train", "dev", "test", "pilot", "smoke"}:
            raise ValueError(f"Line {number}: invalid split")
        if row["language_group"] == "non_speech":
            if normalize(row["transcript"]):
                raise ValueError("Non-speech references must be empty")
        elif not normalize(row["transcript"]):
            raise ValueError("Speech reference must contain words")
        if row["utterance_id"] in ids:
            raise ValueError("Duplicate utterance ID")
        ids.add(row["utterance_id"])
        for field, groups in (("speaker_id", speakers), ("recording_session_id", recordings)):
            if public:
                continue
            previous = groups.setdefault(row[field], row["split"])
            if previous != row["split"]:
                raise ValueError(f"Split leakage for {field}: {row[field]}")
        audio = project_path(row["audio_path"])
        actual_hash = digest(audio)
        if actual_hash != row["audio_sha256"]:
            raise ValueError(f"Audio checksum mismatch: {row['utterance_id']}")
        if actual_hash in hashes:
            raise ValueError("Duplicate audio content; use distinct recordings")
        hashes.add(actual_hash)
        with wave.open(str(audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (1, 2, 16000, "NONE"):
                raise ValueError("Expected mono 16-bit PCM WAV at 16000 Hz")
            frames = wav.getnframes()
            duration = frames / wav.getframerate()
        if public and row.get("evaluation_variant") is True and frames != public_reference["num_samples"]:
            raise ValueError("FLEURS noisy audio must preserve the source frame count")
        if not 0 < duration <= 30:
            raise ValueError("Clips must be greater than zero and at most 30 seconds")
        if row.get("sample_rate") != 16000 or abs(row.get("duration_s", -999) - duration) > 0.02:
            raise ValueError("Manifest sample_rate/duration_s does not match WAV")
        rows.append({**row, "duration_s": duration})
    if not rows:
        raise ValueError("Manifest is empty")
    by_id = {r["utterance_id"]: r for r in rows}
    for row in rows:
        parent = by_id.get(row.get("parent_utterance_id"))
        if parent and parent["split"] != row["split"]:
            raise ValueError("Parent/derivative split leakage")
    return rows


def score(rows, normalized=False):
    import jiwer
    speech = [r for r in rows if r["language_group"] != "non_speech"]
    silence = [r for r in rows if r["language_group"] == "non_speech"]
    transform = normalize if normalized else lambda s: " ".join(s.split())
    result = {"utterances": len(rows), "speech_utterances": len(speech), "non_speech_utterances": len(silence),
              "non_speech_false_transcriptions": sum(bool(transform(r["hypothesis"])) for r in silence)}
    for metric, processor in (("wer", jiwer.process_words), ("cer", jiwer.process_characters)):
        if not speech:
            result[metric] = None
            continue
        out = processor([transform(r["transcript"]) for r in speech], [transform(r["hypothesis"]) for r in speech])
        result[metric] = {"rate": getattr(out, metric), "substitutions": out.substitutions,
                          "deletions": out.deletions, "insertions": out.insertions,
                          "reference_count": out.hits + out.substitutions + out.deletions}
    return result


def summarize(rows):
    groups = defaultdict(list)
    groups["overall"] = rows
    for row in rows:
        for field in ("language_group", "condition", "speaker_id"):
            if field == "speaker_id" and not row.get(field):
                continue
            groups[f"{field}:{row[field]}"].append(row)
        groups[f"language_condition:{row['language_group']}:{row['condition']}"].append(row)
    return {key: {"raw": score(value), "normalized": score(value, True)} for key, value in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Project-relative JSONL")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--split", choices=("pilot", "dev", "test", "smoke"), default="pilot")
    parser.add_argument("--model", default="small", help="Multilingual size or project-local CT2 directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--compute-type", default="int8")
    parser.add_argument("--language", choices=("auto", "ur", "en"), default="auto")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--run-id", help="New output directory name; never overwrites a run")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected rows (export parity checks)")
    args = parser.parse_args()
    manifest = project_path(args.manifest)
    try:
        rows = load_manifest(manifest)
    except (ValueError, OSError, wave.Error, TypeError) as exc:
        parser.error(str(exc))
    selected = [r for r in rows if r["split"] == args.split]
    if args.split == "test":
        parser.error("Held-out decoding uses evaluation.asr.evaluate_whisper_transformers with a freeze record")
    if args.limit:
        selected = selected[:args.limit]
    if not selected:
        parser.error(f"No {args.split} rows")
    if args.beam_size < 1:
        parser.error("beam-size must be positive")
    if args.model.endswith(".en"):
        parser.error("Use a multilingual checkpoint for semester comparisons")
    if args.validate_only:
        print(json.dumps({"validated": len(rows), "selected": len(selected), "manifest_sha256": digest(manifest)}))
        return
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model
    run_id = args.run_id or datetime.now(timezone.utc).strftime("a0-%Y%m%dT%H%M%S-%fZ")
    if Path(run_id).name != run_id or run_id in {".", ".."} or any(c in run_id for c in "/\\:"):
        parser.error("run-id must be a single directory name")
    output = ROOT / "reports/raw/asr" / run_id
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    model_path = project_path(args.model) if (ROOT / args.model).is_dir() else Path(download_model(args.model, cache_dir=str(ROOT / "models/asr")))
    model = WhisperModel(str(model_path), device=args.device, compute_type=args.compute_type, cpu_threads=4, num_workers=1)
    metadata = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                "arguments": vars(args), "manifest_sha256": digest(manifest), "model_path": str(model_path),
                "model_bin_sha256": digest(model_path / "model.bin"), "normalization": VERSION,
                "cer_includes_spaces": True, "python": platform.python_version(), "platform": platform.platform(),
                "versions": {p: version(p) for p in ("faster-whisper", "ctranslate2", "jiwer")},
                "load_seconds_including_download": time.perf_counter() - started,
                "decoding": {"task": "transcribe", "condition_on_previous_text": False, "vad_filter": False,
                             "temperature": 0.0, "cpu_threads": 4, "num_workers": 1},
                "timing_note": "Sequential clip decode including lazy segment consumption; no warmup, not live response latency"}
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    predictions, failures = [], []
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row in selected:
            before = time.perf_counter()
            try:
                segments, info = model.transcribe(str(project_path(row["audio_path"])), language=None if args.language == "auto" else args.language,
                    task="transcribe", beam_size=args.beam_size, condition_on_previous_text=False, vad_filter=False, temperature=0.0)
                text = " ".join(s.text.strip() for s in segments).strip()
                seconds = time.perf_counter() - before
                result = {**row, "hypothesis": text, "detected_language": info.language,
                          "decode_seconds": seconds, "real_time_factor": seconds / row["duration_s"]}
                predictions.append(result)
            except Exception as exc:
                result = {"utterance_id": row["utterance_id"], "error": str(exc)}
                failures.append(result)
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
    summary = {"status": "incomplete" if failures else "complete", "selected": len(selected),
               "successful": len(predictions), "failed": len(failures),
               "note": "Metrics cover successful clips only; any failure invalidates a complete comparison",
               "groups": summarize(predictions) if predictions else {}}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata["status"] = summary["status"]
    (output / "run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"{summary['status']}: {len(predictions)}/{len(selected)} clips; outputs: {output}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
