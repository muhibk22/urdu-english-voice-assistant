"""Check the prepared manifest and pinned Whisper processor without training."""
import argparse
from collections import Counter
import json

import numpy as np

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest
from .prepare_data import read_wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/fleurs-a1.json")
    args = parser.parse_args()
    config = json.loads(project_path(args.config).read_text(encoding="utf-8"))
    manifest = project_path(config["manifest"])
    if digest(manifest) != config["expected_manifest_sha256"]:
        raise ValueError("Frozen manifest checksum mismatch")
    rows = load_manifest(manifest)
    from huggingface_hub import snapshot_download
    from transformers import WhisperProcessor
    directory = snapshot_download(config["model"], revision=config["revision"],
        local_dir=str(ROOT/"models/training"/config["model"].replace("/", "--")/config["revision"]),
        allow_patterns=["*.json", "*.txt"])
    processor = WhisperProcessor.from_pretrained(directory)
    from pathlib import Path
    model_config = json.loads((Path(directory)/"config.json").read_text(encoding="utf-8"))
    lengths = []
    for number, row in enumerate(rows, 1):
        processor.tokenizer.set_prefix_tokens(language=row["label_language"], task="transcribe")
        labels = processor.tokenizer(row["transcript"]).input_ids
        if labels and labels[0] == model_config["decoder_start_token_id"]:
            labels = labels[1:]
        if len(labels) > model_config["max_target_positions"]:
            raise ValueError(f"Decoder labels exceed model capacity: {row['utterance_id']}")
        lengths.append(len(labels))
        if number % 1000 == 0:
            print(f"Checked tokenizer lengths: {number}/{len(rows)}", flush=True)
    shapes = {}
    for language in ("ur", "en"):
        row = next(r for r in rows if r["split"] == "train" and r["language_group"] == language)
        audio = read_wav(project_path(row["audio_path"]))
        features = processor.feature_extractor(audio, sampling_rate=16000).input_features[0]
        if not np.isfinite(features).all() or list(features.shape) != [model_config["num_mel_bins"], 2*model_config["max_source_positions"]]:
            raise ValueError("Whisper feature shape/values are invalid")
        shapes[language] = list(features.shape)
    report = dict(date="2026-11-30", manifest=config["manifest"], manifest_sha256=digest(manifest),
        validated_rows=len(rows), splits=dict(Counter(r["split"] for r in rows)),
        model=config["model"], revision=config["revision"], max_decoder_label_tokens=max(lengths),
        decoder_capacity=model_config["max_target_positions"], feature_shapes=shapes,
        processor_files_sha256={p.name: digest(p) for p in Path(directory).iterdir() if p.is_file() and p.suffix in {".json", ".txt"}},
        ready_for_training_loader=True, speaker_ids_available=False,
        split_limitation="Published FLEURS splits preserved; train/dev speaker independence not locally verifiable",
        model_weights_requested=False, training_started=False)
    (ROOT/"reports/data/FLEURS_TRAINING_PREFLIGHT.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
