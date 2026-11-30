"""Validate a durable checkpoint and completed baseline before resuming a run."""
import json
from pathlib import Path

from common.paths import ROOT, digest, project_path

CHECKPOINT_FILES = ("model.safetensors", "optimizer.pt", "scheduler.pt", "rng_state.pth",
    "trainer_state.json", "training_args.bin", "config.json", "generation_config.json",
    "preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def validate_checkpoint(directory, max_steps):
    directory = Path(directory).resolve()
    for name in CHECKPOINT_FILES:
        path = directory/name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError("Incomplete resume checkpoint: "+name)
    state = json.loads((directory/"trainer_state.json").read_text(encoding="utf-8-sig"))
    if directory.name != f"checkpoint-{state['global_step']}" or state["max_steps"] != max_steps:
        raise ValueError("Checkpoint step or update budget differs from the run")
    return state


def resume_inputs(job, config_path, config):
    status = json.loads((job/"status.json").read_text(encoding="utf-8-sig"))
    if status["stage"] != "paused":
        raise ValueError("Resume requires a paused worker; do not launch duplicate training")
    if status["config_sha256"] != digest(config_path):
        raise ValueError("Paused configuration checksum changed")
    checkpoint = project_path(status["resume_checkpoint"])
    if checkpoint.parent != project_path(config["output"]):
        raise ValueError("Resume checkpoint belongs to another experiment")
    validate_checkpoint(checkpoint, config["max_steps"])
    pause = json.loads((checkpoint.parent/"pause.json").read_text(encoding="utf-8-sig"))
    if pause["checkpoint"] != status["resume_checkpoint"] or pause["config_sha256"] != status["config_sha256"]:
        raise ValueError("Checkpoint pause record differs from the worker status")
    for entry in pause["checkpoint_files"]:
        if not isinstance(entry["name"], str) or Path(entry["name"]).name != entry["name"] or any(char in entry["name"] for char in ("/", "\\", ":")):
            raise ValueError("Invalid checkpoint file in pause record")
        path = checkpoint/entry["name"]
        if path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            raise ValueError("Paused checkpoint changed: "+entry["name"])
    recorded = {entry["name"] for entry in pause["checkpoint_files"]}
    actual = {path.name for path in checkpoint.iterdir() if path.is_file()}
    if not set(CHECKPOINT_FILES).issubset(recorded) or recorded != actual:
        raise ValueError("Pause record does not cover all resume state")
    baseline_path = project_path(status["baseline_directory"])
    if not baseline_path.is_relative_to(ROOT/"reports/raw"):
        raise ValueError("Baseline results must belong to this project")
    baseline = json.loads((baseline_path/"summary.json").read_text(encoding="utf-8-sig"))
    metadata = json.loads((baseline_path/"run.json").read_text(encoding="utf-8-sig"))
    if baseline["status"] != "complete" or baseline["failures"] or baseline["successful"] != baseline["selected"]:
        raise ValueError("Cannot reuse an incomplete baseline")
    if metadata["config"] != config or metadata["manifest_sha256"] != config["expected_manifest_sha256"]:
        raise ValueError("Baseline configuration differs from paused training")
    return status, baseline
