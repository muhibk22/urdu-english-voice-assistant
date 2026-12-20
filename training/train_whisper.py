"""Train a multilingual checkpoint using frozen train/dev manifests."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import load_manifest
from evaluation.normalize_text import normalize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-checkpoint", help="Exact project-relative checkpoint to resume")
    args = parser.parse_args()
    if args.resume_checkpoint and not args.resume:
        parser.error("--resume-checkpoint requires --resume")
    config = json.loads(project_path(args.config).read_text(encoding="utf-8"))
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration, Seq2SeqTrainer, Seq2SeqTrainingArguments, EarlyStoppingCallback, set_seed
    import jiwer
    manifest = project_path(config["manifest"])
    if config.get("expected_manifest_sha256") and digest(manifest) != config["expected_manifest_sha256"]:
        raise ValueError("Training manifest differs from the frozen experiment configuration")
    a3 = config.get("condition") == "A3"
    if a3:
        from .prepare_urduspeech import validate
        if not config.get("expected_manifest_sha256"):
            raise ValueError("A3 needs a frozen data manifest")
        rows = validate(manifest)
    else:
        rows = load_manifest(manifest)
    train = [r for r in rows if r["split"] == "train" and r["language_group"] != "non_speech"]
    dev = [r for r in rows if r["split"] == "dev" and r["language_group"] != "non_speech"]
    if not train or not dev:
        raise ValueError("Requires nonempty validated train and dev splits")
    if any(r["language_group"] == "mixed" and r.get("label_language") not in {"ur", "en"} for r in train+dev):
        raise ValueError("Mixed recordings require an explicit ur/en label_language policy")
    if any(r.get("parent_utterance_id") or r["condition"] == "training_augmented" for r in rows if r["split"] != "train"):
        raise ValueError("Development/test cannot contain training augmentation")
    model_id = config.get("model", "openai/whisper-small")
    if model_id.endswith(".en"):
        raise ValueError("Use multilingual weights")
    if not model_id.startswith("openai/whisper-"):
        raise ValueError("A1/A2 must initialize from original openai/whisper multilingual weights")
    output = project_path(config["output"])
    if not output.is_relative_to(ROOT/"checkpoints"):
        raise ValueError("Training output belongs below ignored checkpoints/")
    if not args.resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        raise ValueError("No run to resume")
    resume_checkpoint = None
    if args.resume:
        from transformers.trainer_utils import get_last_checkpoint
        from .resume_state import validate_checkpoint
        resume_checkpoint = project_path(args.resume_checkpoint) if args.resume_checkpoint else get_last_checkpoint(str(output))
        if not resume_checkpoint or Path(resume_checkpoint).resolve().parent != output:
            raise ValueError("No checkpoint inside this run to resume")
        validate_checkpoint(resume_checkpoint, config.get("max_steps", 500))
    torch.set_num_threads(4)
    set_seed(config.get("seed", 42))
    revision = config.get("revision")
    if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Pin the original model's full commit hash in the experiment configuration")
    if a3:
        weights = "model.safetensors"
        model_directory = project_path("models/training/"+model_id.replace("/", "--")+"/"+revision)
        if digest(model_directory/weights) != config["base_sha256"]:
            raise ValueError("Original Whisper model changed")
    else:
        from huggingface_hub import list_repo_files, snapshot_download
        files = list_repo_files(model_id, revision=revision)
        weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
        model_directory = snapshot_download(model_id, revision=revision,
            local_dir=str(ROOT/"models/training"/model_id.replace("/", "--")/revision), allow_patterns=[weights, "*.json", "*.txt"])
    processor = WhisperProcessor.from_pretrained(model_directory)
    model = WhisperForConditionalGeneration.from_pretrained(model_directory)
    model.config.use_cache = False
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None

    from .whisper_data import SpeechDataset, SpeechCollator, generation_policy
    from .progress import progress_callback
    generation_policy(model, config.get("generation_max_length", 448))
    collate = SpeechCollator(processor, model.config.decoder_start_token_id)

    def metrics(pred):
        labels = np.where(pred.label_ids == -100, processor.tokenizer.pad_token_id, pred.label_ids)
        hypotheses = [normalize(t) for t in processor.batch_decode(pred.predictions, skip_special_tokens=True)]
        references = [normalize(t) for t in processor.batch_decode(labels, skip_special_tokens=True)]
        if a3:
            if len(hypotheses) != len(dev):
                raise ValueError("Incomplete dev predictions")
            references = [normalize(r["transcript"]) for r in dev]
        result = {"wer": jiwer.wer(references, hypotheses), "cer": jiwer.cer(references, hypotheses)}
        if a3:
            for group in ("ur", "en", "mixed"):
                ids = [i for i, row in enumerate(dev) if row["language_group"] == group]
                result["wer_"+group] = jiwer.wer([references[i] for i in ids], [hypotheses[i] for i in ids])
            result["macro_wer"] = sum(result["wer_"+g] for g in ("ur","en","mixed"))/3
        return result

    use_cuda = torch.cuda.is_available() and not config.get("cpu", False)
    if config.get("require_cuda") and not use_cuda:
        raise RuntimeError("This experiment requires CUDA; refusing silent CPU fallback")
    precision = config.get("precision", "fp16")
    if precision not in {"fp16", "bf16"}:
        raise ValueError("CUDA precision must be fp16 or bf16")
    if use_cuda and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("Configured BF16 precision is not supported")
    arguments = Seq2SeqTrainingArguments(output_dir=str(output), max_steps=config.get("max_steps", 500),
        per_device_train_batch_size=config.get("batch_size", 1), per_device_eval_batch_size=1,
        gradient_accumulation_steps=config.get("gradient_accumulation", 8), learning_rate=config.get("learning_rate", 1e-5),
        max_grad_norm=config.get("max_grad_norm", 1.0), logging_nan_inf_filter=False,
        warmup_steps=config.get("warmup_steps", 10), fp16=use_cuda and precision=="fp16", bf16=use_cuda and precision=="bf16", use_cpu=not use_cuda,
        optim=config.get("optim", "adamw_torch"), gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, eval_strategy="steps", eval_steps=config.get("eval_steps", 50),
        save_strategy="steps", save_steps=config.get("eval_steps", 50), logging_steps=1,
        predict_with_generate=True, generation_max_length=config.get("generation_max_length", 448), generation_num_beams=1,
        load_best_model_at_end=not a3, metric_for_best_model="macro_wer" if a3 else "wer", greater_is_better=False,
        save_total_limit=2, dataloader_num_workers=0, dataloader_pin_memory=use_cuda, report_to=[],
        seed=config.get("seed", 42), remove_unused_columns=False, restore_callback_states_from_checkpoint=True)
    provenance = dict(config=config, manifest_sha256=digest(manifest), model_revision=revision,
                      initial_weights_sha256=digest(Path(model_directory)/weights),
                      packages={p: version(p) for p in ("torch", "transformers", "accelerate")}, cuda=use_cuda,
                      train_count=len(train), dev_count=len(dev), test_used=False)
    provenance["hardware"] = dict(cuda_runtime=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if use_cuda else None,
        total_vram_bytes=torch.cuda.get_device_properties(0).total_memory if use_cuda else None)
    provenance["split_policy"] = sorted({r.get("split_policy", "local_speaker_groups") for r in rows})
    provenance["speaker_ids_available_for_all_rows"] = all(bool(r.get("speaker_id")) for r in rows)
    path = output/"provenance.json"
    if args.resume and json.loads(path.read_text(encoding="utf-8")) != provenance:
        raise ValueError("Resume configuration/data/environment changed")
    path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    trainer = Seq2SeqTrainer(model=model, args=arguments, train_dataset=SpeechDataset(train, processor), eval_dataset=SpeechDataset(dev, processor),
                            data_collator=collate, compute_metrics=metrics, processing_class=processor,
                            callbacks=[EarlyStoppingCallback(early_stopping_patience=config.get("patience", 3)), progress_callback(output)])
    if a3 and arguments.world_size != 1:
        raise ValueError("A3 uses a single GPU and an ordered development set")
    trainer.train(resume_from_checkpoint=str(resume_checkpoint) if args.resume else None)
    if a3:
        # Select from durable files without reloading a second GPU model on Windows.
        from .run_a3 import finalize
        finalize(output, output/f"checkpoint-{trainer.state.global_step}", config["max_steps"])
        return
    trainer.save_model(str(output/"selected"))
    processor.save_pretrained(output/"selected")
    trainer.save_state()
    (output/"evaluation.json").write_text(json.dumps(trainer.evaluate(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
