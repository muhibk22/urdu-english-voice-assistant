"""Validate published FLEURS reference labels without inventing speaker IDs."""
import csv
import hashlib
import json
from pathlib import Path

from common.paths import ROOT
from evaluation.asr.evaluate_asr import NOISE_SNR_DB

REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATA = ROOT/"data/public/fleurs"


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def reference_records():
    report = json.loads((DATA/"download_report.json").read_text(encoding="utf-8"))
    if report["status"] != "complete" or report["revision"] != REVISION:
        raise ValueError("FLEURS source download/revision is not verified")
    checksums = {r["file"]: r["sha256"] for r in report["files"] if r["verified"]}
    records = {}
    for language in ("ur_pk", "en_us"):
        for split in ("train", "dev", "test"):
            relative = f"data/{language}/{split}.tsv"
            path = DATA/"source"/relative
            if sha256(path) != checksums[relative]:
                raise ValueError("Published FLEURS transcript file changed")
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                    if len(row) != 7 or Path(row[1]).name != row[1]:
                        raise ValueError("Invalid FLEURS source record")
                    key = (language, split, row[1])
                    if key in records:
                        raise ValueError("Duplicate source filename")
                    records[key] = dict(sentence_id=row[0], transcript=row[2], normalized_transcript=row[3], num_samples=int(row[5]))
    return records


def validate_public_row(row, references):
    if row.get("source_revision") != REVISION or row.get("split_policy") != "published_upstream":
        raise ValueError("FLEURS requires pinned provenance and published splits")
    if row.get("license") != "CC-BY-4.0" or row.get("transcript_origin") != "upstream_raw":
        raise ValueError("FLEURS licence/transcript provenance is missing")
    if row.get("speaker_id") is not None or row.get("recording_session_id") is not None:
        raise ValueError("FLEURS does not publish speaker/session IDs; do not invent them")
    if row.get("reviewed") is not False or row.get("review_status") != "upstream_published":
        raise ValueError("FLEURS labels are source-verified, not locally human-reviewed")
    key = (row.get("source_language"), row.get("source_split"), row.get("source_filename"))
    if key not in references:
        raise ValueError("Unknown FLEURS source record")
    reference = references[key]
    language = "ur" if key[0] == "ur_pk" else "en"
    if row.get("split") != key[1] or row.get("language_group") != language or row.get("label_language") != language:
        raise ValueError("FLEURS split/language does not match the source")
    if row.get("transcript") != reference["transcript"] or row.get("source_sentence_id") != reference["sentence_id"]:
        raise ValueError("FLEURS reference transcript/sentence ID changed")
    if row.get("prompt_id") != "fleurs-sentence-"+reference["sentence_id"]:
        raise ValueError("FLEURS prompt identity changed")
    expected = f"fleurs-{key[0]}-{key[1]}-{Path(key[2]).stem}"
    utterance_id = row.get("utterance_id")
    condition = row.get("condition")
    is_evaluation = row.get("evaluation_variant") is True
    if utterance_id == expected and condition == "original" and not is_evaluation:
        return reference
    if row.get("parent_utterance_id") == expected:
        if (key[1] == "train" and condition == "training_augmented"
                and row.get("augmentation") and not is_evaluation and utterance_id != expected):
            return reference
        if key[1] == "test" and is_evaluation and not row.get("augmentation"):
            noise_hash = row.get("noise_sha256")
            valid_hash = (isinstance(noise_hash, str) and len(noise_hash) == 64
                          and all(c in "0123456789abcdef" for c in noise_hash))
            if valid_hash and any(
                condition == f"noise_{snr}db" and utterance_id == f"{expected}-{snr}db"
                for snr in NOISE_SNR_DB
            ):
                return reference
    raise ValueError("Invalid FLEURS derivative record")
