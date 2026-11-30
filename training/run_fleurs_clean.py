"""Sequential baseline, clean training and development comparison worker."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

from common.paths import ROOT, digest, project_path
from .progress import save_json


def now():
    return datetime.now(timezone(timedelta(hours=5))).isoformat(timespec="seconds")


def report_directory(status):
    directory = project_path(status.get("report_directory", "reports"))
    if not directory.is_relative_to(ROOT/"reports") or directory.is_relative_to(ROOT/"reports/raw"):
        raise ValueError("Aggregate run reports belong under reports/, outside reports/raw/")
    return directory


def write_report(status, baseline=None, selected=None):
    lines = ["# Whisper baseline and clean fine tuning", "", f"Updated Asia Karachi: {now()}", "",
        f"Current stage: {status['stage']}", "", f"Run config: `{status['config']}`", "",
        "The 660-clip development split is used for baseline scoring and checkpoint selection. The 946-clip test split remains reserved for the final controlled comparison.", "",
        "Both evaluations use the pinned Transformers backend, greedy automatic-language transcription, the run-configured autocast precision, attention masks and the same normalization. Raw predictions stay under ignored reports/raw.", ""]
    if baseline:
        lines += ["| Development group | A0 normalized WER | A0 normalized CER | A1 normalized WER | A1 normalized CER |", "| --- | --- | --- | --- | --- |"]
        for group in ("overall", "language_group:ur", "language_group:en"):
            a = baseline["groups"][group]["normalized"]
            b = selected["groups"][group]["normalized"] if selected else None
            values = [f"{100*a['wer']['rate']:.2f}%", f"{100*a['cer']['rate']:.2f}%",
                      f"{100*b['wer']['rate']:.2f}%" if b else "Pending", f"{100*b['cer']['rate']:.2f}%" if b else "Pending"]
            lines.append("| "+group+" | "+" | ".join(values)+" |")
        lines += ["", "These are development results, not final test results. No code-switched speech is included in this public dataset.", ""]
    lines += [f"Job state: `{status['job_directory']}/status.json`", "",
              "Training checkpoint/progress locations are taken from the run config. See training_events.jsonl, progress.json and Trainer checkpoints in that output directory.", "",
              "Published FLEURS splits are preserved. Per-clip speaker IDs are unavailable; independent local train/development speaker separation is not claimed.", ""]
    if status.get("error"):
        lines += ["Failure: "+status["error"], ""]
    if status.get("resume_checkpoint"):
        lines += ["Durable resume checkpoint: `"+status["resume_checkpoint"]+"`.", "",
                  "Resume the existing worker with `--resume`; it reuses the completed baseline and restores model, optimizer, scheduler, RNG, callback and Trainer state.", ""]
    if status.get("pause_verification"):
        verification = status.get("pause_verification_report", "reports/fleurs-clean-002/FLEURS_PAUSE_VERIFICATION.json")
        lines += ["Pause checkpoint verification: **"+status["pause_verification"]+"**. See `"+verification+"`.", ""]
    if status["stage"] == "pause_pending_checkpoint":
        lines += [f"Pause requested: waiting for complete checkpoint {status['pause_target_step']} before stopping the verified worker processes. Training is still active until status becomes paused.", ""]
    reports = report_directory(status)
    reports.mkdir(parents=True, exist_ok=True)
    (reports/"FLEURS_CLEAN_RUN.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", default="fleurs-clean-001")
    parser.add_argument("--resume", action="store_true", help="Continue a paused run without repeating baseline scoring")
    parser.add_argument("--baseline-from", help="Reuse a completed pretrained dev evaluation directory instead of decoding it again")
    args = parser.parse_args()
    if Path(args.run_id).name != args.run_id or any(c in args.run_id for c in "/\\:"):
        parser.error("run-id must be a directory name")
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_reports = config.get("report_directory", "reports")
    reports = report_directory({"report_directory": configured_reports})
    job = ROOT/"runs"/args.run_id
    baseline, selected = None, None
    if args.resume:
        from .resume_state import resume_inputs
        status, baseline = resume_inputs(job, config_path, config)
        if status.get("report_directory", "reports") != configured_reports:
            raise ValueError("Paused report directory differs from run configuration")
        status["resumed_at"] = now()
    else:
        if reports != ROOT/"reports" and reports.exists():
            raise FileExistsError("Fresh run report directory already exists; choose a new run/configuration")
        job.mkdir(parents=True, exist_ok=False)
        status = dict(stage="baseline", started=now(), config=args.config, config_sha256=digest(config_path),
                      job_directory=job.relative_to(ROOT).as_posix(), report_directory=configured_reports,
                      test_split_evaluated=False)
    def stage(value):
        status.update(stage=value, updated=now())
        save_json(job/"status.json", status)
        write_report(status, baseline, selected)
        print(value, now(), flush=True)
    def run(module, *arguments):
        subprocess.run([sys.executable, "-u", "-m", module, *arguments], cwd=ROOT, check=True)
    try:
        if not args.resume:
            stage("baseline")
            if args.baseline_from:
                a0_dir = args.baseline_from
                baseline = json.loads((project_path(a0_dir)/"summary.json").read_text(encoding="utf-8"))
                if baseline.get("status") != "complete":
                    raise ValueError("Reused baseline is incomplete")
            else:
                a0_dir = f"reports/raw/asr/{args.run_id}-a0-dev"
                run("evaluation.asr.evaluate_whisper_transformers", "--config", args.config, "--output", a0_dir)
                baseline = json.loads((ROOT/a0_dir/"summary.json").read_text(encoding="utf-8"))
            save_json(reports/"FLEURS_BASELINE_DEV.json", baseline)
            status["baseline_directory"] = a0_dir
        stage("clean_fine_tuning")
        resume_arguments = ["--resume", "--resume-checkpoint", status["resume_checkpoint"]] if args.resume else []
        run("training.train_whisper", "--config", args.config, *resume_arguments)
        stage("selected_checkpoint_development_evaluation")
        a1_dir = f"reports/raw/asr/{args.run_id}-a1-dev"
        run("evaluation.asr.evaluate_whisper_transformers", "--config", args.config, "--output", a1_dir,
            "--model", config["output"]+"/selected")
        selected = json.loads((ROOT/a1_dir/"summary.json").read_text(encoding="utf-8"))
        comparison = dict(config=config, a0=baseline, a1=selected, test_split_evaluated=False,
                          note="Clean-run development comparison; augmentation and final test evaluation remain separate")
        save_json(reports/"FLEURS_CLEAN_DEV_COMPARISON.json", comparison)
        stage("complete")
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        stage("failed")
        raise


if __name__ == "__main__":
    main()
