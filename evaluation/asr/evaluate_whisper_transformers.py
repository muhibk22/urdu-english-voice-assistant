"""Pinned Transformers Whisper evaluation using the training decoding policy."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import time

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest, summarize
from training.progress import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", help="Selected local checkpoint; omit for pinned pretrained weights")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--manifest", help="Evaluation manifest overriding the config manifest (noisy or derived test sets)")
    parser.add_argument("--language-policy", choices=("auto", "hint"), default="auto",
                        help="hint forces each row's label_language; mixed rows always use auto")
    parser.add_argument("--freeze", help="Frozen evaluation record; required for the held-out test split")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N selected rows (parity checks)")
    args = parser.parse_args()
    config = json.loads(project_path(args.config).read_text(encoding="utf-8"))
    if args.manifest:
        manifest = project_path(args.manifest)
        from evaluation.asr.derived_sets import load_any_manifest
        all_rows = load_any_manifest(manifest)
    else:
        manifest = project_path(config["manifest"])
        if digest(manifest) != config["expected_manifest_sha256"]:
            raise ValueError("Frozen manifest checksum changed")
        all_rows = load_manifest(manifest)
    rows = [r for r in all_rows if r["split"] == args.split]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("Selected split is empty")
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration, set_seed
    from training.whisper_data import audio_features, generation_policy
    from training.prepare_data import read_wav
    torch.set_num_threads(4)
    set_seed(config.get("seed", 42))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA execution is required for this run; no silent CPU fallback")
    precision = config.get("precision", "fp16")
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if args.device == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 execution is unavailable")
    output = project_path(args.output)
    if not output.is_relative_to(ROOT/"reports/raw"):
        raise ValueError("Detailed predictions belong under reports/raw/")
    if output.exists():
        raise FileExistsError(output)
    if args.model:
        directory = project_path(args.model)
    else:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(config["model"], revision=config["revision"],
            local_dir=str(ROOT/"models/training"/config["model"].replace("/", "--")/config["revision"]),
            allow_patterns=["model.safetensors", "*.json", "*.txt"]))
    processor = WhisperProcessor.from_pretrained(str(directory))
    weights_sha256 = digest(directory/"model.safetensors")
    if args.split == "test":
        from evaluation.asr.freeze import verify_model
        if not args.freeze:
            raise ValueError("Held-out evaluation requires --freeze; freeze models and decoding first")
        verify_model(project_path(args.freeze), weights_sha256, args.language_policy, digest(manifest))
    output.mkdir(parents=True, exist_ok=False)
    model = WhisperForConditionalGeneration.from_pretrained(str(directory)).to(args.device).eval()
    generation_policy(model, config.get("generation_max_length", 448))
    model.config.use_cache = True
    metadata = dict(status="running", backend="transformers", config=config,
        manifest_sha256=digest(manifest), split=args.split, selected=len(rows), model_directory=str(directory),
        weights_sha256=weights_sha256, device=args.device, evaluation_manifest=str(manifest),
        language_policy=args.language_policy, freeze=args.freeze,
        parameter_dtype=str(next(model.parameters()).dtype), compute="autocast-"+precision if args.device == "cuda" else "float32",
        hardware=dict(cuda_runtime=torch.version.cuda,
            gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else None,
            total_vram_bytes=torch.cuda.get_device_properties(0).total_memory if args.device == "cuda" else None),
        generation=dict(language="auto" if args.language_policy == "auto" else "label_language hint", task="transcribe", num_beams=1, do_sample=False, use_cache=True,
                        max_length=config.get("generation_max_length", 448), return_timestamps=False),
        versions={p: version(p) for p in ("torch", "transformers", "jiwer")})
    save_json(output/"run.json", metadata)
    predictions, failures = [], []
    started = time.perf_counter()
    with (output/"predictions.jsonl").open("w", encoding="utf-8") as handle:
        for number, row in enumerate(rows, 1):
            before = time.perf_counter()
            try:
                values = audio_features(processor, read_wav(project_path(row["audio_path"])))
                inputs = {key: torch.tensor(value).unsqueeze(0).to(args.device) for key, value in values.items()}
                if args.device == "cuda":
                    torch.cuda.synchronize()
                with torch.inference_mode(), torch.autocast(device_type=args.device, dtype=dtype, enabled=args.device == "cuda"):
                    hint = row.get("label_language") if args.language_policy == "hint" and row["language_group"] in ("ur", "en") else None
                    generated = model.generate(**inputs, **({"language": hint, "task": "transcribe"} if hint else {}))
                if args.device == "cuda":
                    torch.cuda.synchronize()
                text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
                seconds = time.perf_counter()-before
                result = {**row, "hypothesis": text, "decode_seconds": seconds, "real_time_factor": seconds/row["duration_s"]}
                predictions.append(result)
            except Exception as exc:
                failures.append(dict(utterance_id=row["utterance_id"], error=str(exc)))
                result = failures[-1]
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
            handle.write(json.dumps(result, ensure_ascii=False)+"\n")
            handle.flush()
            save_json(output/"progress.json", dict(processed=number, selected=len(rows), successful=len(predictions),
                failures=len(failures), elapsed_seconds=time.perf_counter()-started))
            if number % 10 == 0:
                print(f"{args.split}: {number}/{len(rows)}, failures={len(failures)}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
            if failures:
                # A failed subset must not be mistaken for a full baseline.
                break
    summary = dict(status="incomplete" if failures or len(predictions)!=len(rows) else "complete",
                   selected=len(rows), successful=len(predictions), failures=failures,
                   elapsed_seconds=time.perf_counter()-started, groups=summarize(predictions) if predictions else {},
                   split=args.split, note="Development results are for model selection, not held-out generalization" if args.split=="dev" else "Held-out evaluation")
    save_json(output/"summary.json", summary)
    metadata["status"] = summary["status"]
    save_json(output/"run.json", metadata)
    print(json.dumps(summary["groups"].get("overall", {}), indent=2), flush=True)
    if summary["status"] != "complete":
        raise SystemExit("Evaluation incomplete; see failure records")


if __name__ == "__main__":
    main()
