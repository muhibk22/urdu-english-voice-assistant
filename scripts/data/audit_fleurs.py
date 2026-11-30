"""Audit downloaded FLEURS pairings and create a local clip index.

This preserves published splits and never fabricates missing speaker IDs.
"""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"data/public/fleurs"


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        # FLEURS has literal quotation marks in text, not CSV-quoted fields.
        yield from csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)


def main():
    download = json.loads((DATA/"download_report.json").read_text(encoding="utf-8"))
    if download["status"] != "complete":
        raise ValueError("Wait for verified downloads and extraction to complete")
    counts, formats, issues = {}, Counter(), []
    sentence_splits = defaultdict(set)
    records = []
    for language in ("ur_pk", "en_us"):
        for split in ("train", "dev", "test"):
            tsv = DATA/f"source/data/{language}/{split}.tsv"
            folder = DATA/f"audio/{language}/{split}"
            seen = set()
            durations = []
            over_30 = 0
            for number, row in enumerate(read_tsv(tsv), 1):
                if len(row) != 7:
                    issues.append(dict(language=language, split=split, row=number, error="Unexpected TSV columns"))
                    continue
                identifier, filename, raw, normalized, _, num_samples = row[:6]
                if Path(filename).name != filename or filename in seen:
                    issues.append(dict(language=language, split=split, row=number, error="Unsafe or duplicate filename"))
                    continue
                seen.add(filename)
                path = folder/filename
                if not path.exists() or not raw.strip() or not normalized.strip():
                    issues.append(dict(language=language, split=split, row=number, error="Missing audio/transcript"))
                    continue
                try:
                    info = sf.info(path)
                    if info.samplerate != 16000 or info.channels != 1 or info.frames != int(num_samples):
                        raise ValueError("WAV header does not match TSV samples/16kHz/mono")
                except Exception as exc:
                    issues.append(dict(language=language, split=split, row=number, error=str(exc)))
                    continue
                duration = info.frames/info.samplerate
                durations.append(duration)
                over_30 += duration > 30
                formats[info.subtype] += 1
                sentence_splits[identifier].add(split)
                records.append(dict(clip_id=f"fleurs-{language}-{split}-{Path(filename).stem}",
                    upstream_sentence_id=identifier, language=language, split=split,
                    audio_path=path.relative_to(ROOT).as_posix(), raw_transcription=raw,
                    normalized_transcription=normalized, sample_rate=info.samplerate, duration_s=duration,
                    audio_subtype=info.subtype, source_revision=download["revision"],
                    speaker_id_available=False, human_spot_checked_locally=False))
            extra = sorted(p.name for p in folder.glob("*.wav") if p.name not in seen)
            if extra:
                issues.append(dict(language=language, split=split, error="Extracted audio absent from TSV", count=len(extra)))
            counts[f"{language}/{split}"] = dict(clips=len(durations), duration_hours=sum(durations)/3600,
                max_duration_s=max(durations) if durations else None, clips_over_30s=over_30)
    with (DATA/"clip_index.jsonl").open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=False)+"\n")
    report = dict(dataset="google/fleurs", revision=download["revision"], downloaded_date="2026-11-30",
        license="CC-BY-4.0", source="https://huggingface.co/datasets/google/fleurs", download_bytes=download["expected_bytes"],
        downloaded_files=len(download["files"]), all_download_files_integrity_verified=all(r["verified"] for r in download["files"]),
        counts=counts, total_clips=len(records), total_hours=sum(v["duration_hours"] for v in counts.values()),
        audio_subtypes=dict(formats), structural_issues=issues,
        sentence_ids_present_in_multiple_splits=sum(len(splits)>1 for splits in sentence_splits.values()),
        upstream_splits_preserved=True, speaker_ids_present_in_tsv=False,
        upstream_test_speaker_separation_claim="FLEURS paper section 2.1 reports test speakers disjoint from train/dev",
        speaker_separation_independently_audited=False,
        local_human_transcript_review_performed=False, training_started=False,
        compatibility_note="Local clip index is not yet the project's training manifest. Do not invent per-clip speaker IDs. Audit upstream split guarantees, duration limits and transcript conventions before importing.")
    destination = ROOT/"reports/data/FLEURS_DATASET_SUMMARY.json"
    destination.write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("total_clips", "total_hours", "counts", "structural_issues", "sentence_ids_present_in_multiple_splits")}, indent=2))
    if issues:
        raise SystemExit("Dataset structural audit found issues")


if __name__ == "__main__":
    main()
