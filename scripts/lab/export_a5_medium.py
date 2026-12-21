"""Export the laptop's A5 (Whisper Medium + LoRA, best dev checkpoint) for the app.

Merges the rank-16 LoRA adapters (scale alpha/r = 2) into the original Whisper Medium weights,
saves a Hugging Face copy and converts it to CTranslate2 float16 for faster-whisper.
Reads only weights and metadata; the training run folder is never modified.

    .venv\\Scripts\\python.exe scripts\\lab\\export_a5_medium.py
    .venv\\Scripts\\python.exe scripts\\lab\\export_a5_medium.py --run <run folder with best.json> --name A7-medium-desktop --title "A7 Medium (desktop)"
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
AWAAZ = Path(r"C:\AwaazLocal")
RUN = AWAAZ/"runs/awaaz-night/laptop/A5"
BASE = AWAAZ/"models/training/openai--whisper-medium/abdf7c39ab9d0397620ccaea8974cc764cd0953e"
BASE_SHA = "62f73550fa6db24b0c6f6c5962bd0dae80fa644e93cde9cd9c3792971b47fd28"
SCALE = 2.0  # alpha 32 / rank 16, as in training.overnight.Adapter


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=str(RUN), help="run folder holding best.json and the step-XXXXX.pt/.json pair")
    parser.add_argument("--name", default="A5-medium-ct2-fp16", help="folder name under models/asr-deploy")
    parser.add_argument("--title", default="A5 Medium (laptop)", help="name shown in the Call page and ASR Lab")
    parser.add_argument("--note", default="Overnight Awaaz run on the laptop; dev-selected checkpoint.")
    args = parser.parse_args()
    run = Path(args.run)
    name = args.name if args.name.endswith("-ct2-fp16") else args.name + "-ct2-fp16"
    HF_OUT = ROOT/"models/merged-hf"/name.replace("-ct2-fp16", "")
    CT2_OUT = ROOT/"models/asr-deploy"/name
    best = json.loads((run/"best.json").read_text("utf8"))
    step = best["step"]
    pt = run/f"step-{step:05d}.pt"
    meta = json.loads(pt.with_suffix(".json").read_text("utf8"))
    digest = sha256(pt)
    if digest != meta["sha256"]:
        raise SystemExit(f"Checkpoint hash mismatch for step {step}")
    selection = run/"test-selection.json"
    if selection.exists():
        sel = json.loads(selection.read_text("utf8"))
        if sel.get("step") not in (None, step):
            raise SystemExit(f"best.json step {step} differs from test-selection.json {sel.get('step')}")
    if sha256(BASE/"model.safetensors") != BASE_SHA:
        raise SystemExit("Whisper Medium base hash mismatch")
    print(f"{run.name} best step {step}, checkpoint verified")

    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    model = WhisperForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32, local_files_only=True)
    ck = torch.load(pt, map_location="cpu", weights_only=True)
    if ck.get("method", "lora") != "lora":
        raise SystemExit("Expected a LoRA checkpoint")
    adapter = ck["adapter"]
    modules = sorted({k.rsplit(".", 2)[0] for k in adapter})
    with torch.no_grad():
        for name in modules:
            down = adapter[f"{name}.down.weight"].float()
            up = adapter[f"{name}.up.weight"].float()
            layer = model.get_submodule(name)
            layer.weight += SCALE * (up @ down)
    print(f"merged {len(modules)} adapted projections ({sum(t.numel() for t in adapter.values())} adapter parameters)")

    if HF_OUT.exists():
        shutil.rmtree(HF_OUT)
    model.save_pretrained(HF_OUT, safe_serialization=True)
    WhisperProcessor.from_pretrained(BASE, local_files_only=True).save_pretrained(HF_OUT)
    for name in ("generation_config.json", "added_tokens.json", "normalizer.json"):
        if (BASE/name).exists():
            shutil.copy2(BASE/name, HF_OUT/name)

    from ctranslate2.converters import TransformersConverter
    if CT2_OUT.exists():
        shutil.rmtree(CT2_OUT)
    TransformersConverter(str(HF_OUT), copy_files=["tokenizer.json", "preprocessor_config.json"]).convert(
        str(CT2_OUT), quantization="float16")
    record = dict(name=f"{name}-step{step}", title=args.title, note=args.note, base="openai/whisper-medium",
                  base_revision=BASE.name, base_sha256=BASE_SHA, checkpoint=str(pt), checkpoint_sha256=digest,
                  step=step, lora=dict(rank=16, alpha=32, targets="q_proj,v_proj", scale=SCALE),
                  format="ctranslate2 float16")
    (CT2_OUT/"EXPORT.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print("CT2 export written:", CT2_OUT)
    print("EXPORT_OK")


if __name__ == "__main__":
    main()
