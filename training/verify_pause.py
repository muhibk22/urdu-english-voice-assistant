"""Verify a stopped Whisper checkpoint on CPU and document the durable pause."""
import argparse
from datetime import datetime, timedelta, timezone
import json

from common.paths import ROOT, project_path
from .progress import save_json
from .resume_state import resume_inputs
from .run_fleurs_clean import report_directory, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    job = project_path("runs/"+args.run_id)
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    status, baseline = resume_inputs(job, config_path, config)
    checkpoint = project_path(status["resume_checkpoint"])
    pause = json.loads((checkpoint.parent/"pause.json").read_text(encoding="utf-8-sig"))
    if pause.get("worker_stopped") is not True:
        raise ValueError("Missing process-stop confirmation from the pause controller")
    import torch
    from safetensors import safe_open
    # These are our own Trainer-created files, hashed only after all writers stopped.
    optimizer = torch.load(checkpoint/"optimizer.pt", map_location="cpu", weights_only=True)
    scheduler = torch.load(checkpoint/"scheduler.pt", map_location="cpu", weights_only=True)
    rng = torch.load(checkpoint/"rng_state.pth", map_location="cpu", weights_only=False)
    state = json.loads((checkpoint/"trainer_state.json").read_text(encoding="utf-8-sig"))
    if not optimizer["state"] or scheduler["last_epoch"] != state["global_step"]:
        raise ValueError("Optimizer/scheduler state is missing or mismatched")
    if not {"python", "numpy", "cpu", "cuda"}.issubset(rng):
        raise ValueError("CPU/CUDA RNG state is incomplete")
    with safe_open(str(checkpoint/"model.safetensors"), framework="pt", device="cpu") as weights:
        keys = list(weights.keys())
        if not keys or not torch.isfinite(weights.get_tensor(keys[0])).all():
            raise ValueError("Saved model cannot be read or contains invalid sampled values")
    verified_at = datetime.now(timezone(timedelta(hours=5))).isoformat(timespec="seconds")
    evaluations = [row for row in state["log_history"] if "eval_wer" in row]
    result = dict(status="passed", verified_at=verified_at, checkpoint=status["resume_checkpoint"],
        step=state["global_step"], maximum_total_steps=config["max_steps"], worker_stopped=True,
        checkpoint_hashes_verified=True, model_tensor_count=len(keys), optimizer_state_readable=True,
        scheduler_last_epoch=scheduler["last_epoch"], cpu_cuda_rng_state_readable=True,
        trainer_state_readable=True, callback_state_names=list(state.get("stateful_callbacks", {})),
        latest_development_evaluation=evaluations[-1] if evaluations else None,
        baseline_completed=True, test_split_evaluated=False,
        note="Checkpoint deserialization verified on CPU; production training has not been resumed")
    reports = report_directory(status)
    verification_path = reports/"FLEURS_PAUSE_VERIFICATION.json"
    save_json(verification_path, result)
    status["pause_verification"] = "passed"
    status["pause_verification_report"] = verification_path.relative_to(ROOT).as_posix()
    status["pause_verified_at"] = verified_at
    save_json(job/"status.json", status)
    write_report(status, baseline)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
