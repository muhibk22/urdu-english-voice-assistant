"""One-command, resumable UrduSpeech A3 pilot. No benchmark or test evaluation."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from common.paths import ROOT, digest, project_path
from training.progress import save_json
from training.urduspeech_download import CACHE, read, download
from training.resume_state import validate_checkpoint

APP = ROOT/".venv/Scripts/python.exe"
TRAIN = ROOT/".venv-train/Scripts/python.exe"


def relative(path):
    return path.relative_to(ROOT).as_posix()


def invoke(python, module, *args):
    cmd = [str(python), "-B", "-u", "-m", module, *map(str,args)]
    print(">", " ".join(cmd),flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHONFAULTHANDLER": "1",
                                                  "PYTHONIOENCODING": "utf-8"})


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen inputs changed at {path}")
    else:
        save_json(path, value)


def controls(job):
    baseline = read(ROOT/"reports/checks/CARDS_AUTO_001.json")["models"]
    for name, row in baseline.items():
        row.pop("mixed_diagnostic",None)
        if digest(project_path(row["path"])/"model.bin") != row["model_sha256"]:
            raise ValueError(f"{name} differs from the automatic 12-card comparison")
    freeze(job/"controls.json", baseline)


def finalize(output, folder, max_steps):
    state = read(folder/"trainer_state.json")
    best = project_path(state["best_model_checkpoint"])
    if best.parent != output:
        raise ValueError("Invalid best checkpoint")
    validate_checkpoint(best,max_steps)
    metrics = next(x for x in state["log_history"] if x["step"] == state["best_global_step"]
                   and "eval_macro_wer" in x)
    shutil.copytree(best,output/"selected",dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.pt","*.pth","*.bin","trainer_state.json"))
    if digest(output/"selected/model.safetensors") != digest(best/"model.safetensors"):
        raise ValueError("Selected weight copy failed")
    save_json(output/"trainer_state.json",state)
    save_json(output/"evaluation.json",metrics)


def protocol(job, manifest, smoke):
    cfg = read(ROOT/"configs/urduspeech-a3-001.json")
    n = sum(json.loads(line)["split"]=="train" for line in manifest.read_bytes().splitlines())
    batch = cfg["batch_size"] * cfg["gradient_accumulation"]
    if n % (2*batch):
        raise ValueError("Uneven half epoch")
    half = n//(2*batch)
    cfg.update(manifest=relative(manifest),expected_manifest_sha256=digest(manifest),
               max_steps=2 if smoke else 2*half*cfg["epochs"],eval_steps=half)
    if smoke:
        cfg.update(warmup_steps=0,epochs=1)
    freeze(job/"protocol.json",cfg)
    return cfg


def train(job, manifest, smoke):
    cfg = protocol(job, manifest, smoke)
    for attempt in range(1,101):
        output = ROOT/"checkpoints"/job.name/f"attempt-{attempt:03}"
        config = job/f"train-{attempt:03}.json"
        if output.exists() and not config.exists():
            raise FileExistsError(output)
        freeze(config,dict(cfg,output=relative(output)))
        resume = []
        if output.exists():
            if (output/"evaluation.json").exists() and (output/"selected/model.safetensors").is_file():
                read(output/"evaluation.json")
                return output
            good = []
            for folder in output.glob("checkpoint-*"):
                try:
                    step = validate_checkpoint(folder,cfg["max_steps"])["global_step"]
                    good.append((step,folder))
                except (ValueError,KeyError,OSError):
                    print("Ignoring incomplete checkpoint",folder)
            if not good:
                print("No complete checkpoint. Preserving interrupted attempt",attempt)
                continue
            step, folder = max(good)
            state = read(folder/"trainer_state.json")
            since_best = (step - state["best_global_step"]) // cfg["eval_steps"]
            if step >= cfg["max_steps"] or since_best >= cfg["patience"]:
                # Interrupted during final evaluation/export. Recover the selected model.
                finalize(output, folder, cfg["max_steps"])
                return output
            resume = ["--resume","--resume-checkpoint",relative(folder)]
        invoke(TRAIN,"training.train_whisper","--config",relative(config),*resume)
        return output
    raise RuntimeError("Too many incomplete attempts")


def export(job, output):
    target = ROOT/"models/asr-deploy"/(job.name+"-ct2-fp16")
    stamp = job/"export.json"
    weights = digest(output/"selected/model.safetensors")
    if not target.exists():
        temp = target.with_name(target.name+"-building-"+str(os.getpid()))
        invoke(APP,"training.export_whisper","--model",relative(output/"selected"),"--output",relative(temp),
               "--quantization","float16")
        record = dict(weights=weights,export=digest(temp/"model.bin"))
        freeze(stamp,record)
        temp.rename(target)
    if read(stamp) != dict(weights=weights,export=digest(target/"model.bin")):
        raise ValueError("Export differs from this run")
    return target


def evaluate(job):
    from evaluation.asr.lab_compare import compare, personal, table
    controls(job)
    output = project_path(read(job/"model.json")["checkpoint"])
    cfg = read(job/"protocol.json")
    manifest = project_path(cfg["manifest"])
    if digest(manifest) != cfg["expected_manifest_sha256"]:
        raise ValueError("Manifest changed")
    dev = [r for r in map(json.loads,manifest.read_bytes().splitlines()) if r["split"]=="dev"]
    stats = read(manifest.parent/"stats.json")
    state = read(output/"trainer_state.json")
    provenance = read(output/"provenance.json")
    report = ROOT/"reports"/job.name
    report.mkdir(parents=True,exist_ok=True)
    lines = ["# "+job.name+" | automatic language detection", "",
             "Smoke test only. Discard these scores." if "smoke" in job.name else
             "Development comparison and a familiar one-speaker pilot. Both are exploratory.",
             "", "## Training", "", f"GPU {provenance['hardware']['gpu']}. Seed {cfg['seed']}. "
             f"Completed {state['global_step']} of {cfg['max_steps']} updates. "
             f"Selected step {state['best_global_step']} with development macro WER {state['best_metric']:.2%}.",
             "", "| Source | Clips | Hours |", "|---|---:|---:|"]
    lines += [f"| {k} | {v} | {stats['seconds'][k]/3600:.3f} |" for k,v in stats["counts"].items()]
    lines += ["","Replay uses FLEURS English training audio. All other rows use UrduSpeech.",
              f"Manifest SHA-256 `{digest(manifest)}`",
              "", "## Checkpoint history", "",
              "| Step | Loss | Urdu WER | English WER | Mixed WER | Macro WER |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in state["log_history"]:
        if "eval_macro_wer" in row:
            lines.append(f"| {row['step']} | {row['eval_loss']:.4f} | " +
                         " | ".join(f"{row['eval_'+k]:.2%}" for k in ("wer_ur","wer_en","wer_mixed","macro_wer"))+" |")
    results = {}
    for kind,samples in [("dev",dev),("cards",personal())]:
        raw = ROOT/"reports/raw/asr"/job.name/kind
        result = compare(raw,samples,job.name)
        results[kind] = result
        lines += ["","## "+("UrduSpeech development" if kind=="dev" else "Personal admissions cards"),""]
        for variant in ("clean","raw"):
            lines += ["", "### "+("Lab cleanup enabled" if variant=="clean" else "Lab cleanup disabled"),"",
                      table(result[variant]),""]
        lines += ["### Script retention on mixed clips after cleanup", "",
                  "| Model | Both scripts in output | Exact Latin token matches |",
                  "|---|---:|---:|"]
        for name,entry in result["models"].items():
            d = entry["mixed_diagnostic"]
            lines.append(f"| {name} | {d['both_scripts']} / {d['clips']} | "
                         f"{d['matched_latin_tokens']} / {d['latin_tokens']} |")
        lines += ["", "Latin token matches count exact normalized words within the same clip, "
                  "including repeats up to their reference count. This ignores order and meaning.", ""]
        clean = result["clean"]
        for name in ("A0","A1-003","A2-001"):
            d = clean["A3"]["macro_wer"]-clean[name]["macro_wer"]
            lines.append(f"- A3 minus {name} with cleanup, macro WER {100*d:+.2f} percentage points.")
    lines += ["","## Interpretation","",
              "Lower is better. Macro WER weights Urdu, English and mixed equally. The trainer selects on raw Transformers "
              "development outputs. The tables compare CTranslate2 FP16 with identical automatic decoding on each input. "
              "Differences also reflect training budget, learning rate and corpus. Speaker labels and source transcripts "
              "can be imperfect. No benchmark, FLEURS test or new independent local test was scored. "
              "Deployment stays unchanged. See [protocol](../../docs/A3_EXPERIMENT.md)."]
    save_json(report/"results.json",dict(config=cfg,training=provenance,stats=stats,metrics=results,
                                        selected=state["best_global_step"],export=read(job/"export.json")))
    from training.urduspeech_download import save
    save(report/"RESULTS.md",("\n".join(lines)+"\n").encode())
    print(report/"RESULTS.md")


def main():
    from filelock import FileLock
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--evaluate",action="store_true")
    args = parser.parse_args()
    job = ROOT/"runs"/("A3-001-smoke" if args.smoke else "A3-001")
    job.mkdir(parents=True,exist_ok=True)
    if args.evaluate:
        evaluate(job)
        return
    def stage(name, **extra):
        print(datetime.now().isoformat(timespec="seconds"),name,flush=True)
        save_json(job/"status.json",dict(stage=name,utc=datetime.now(timezone.utc).isoformat(),**extra))
    with FileLock(str(job/"pipeline.lock"),timeout=0):
        if (job/"status.json").exists() and read(job/"status.json")["stage"]=="complete":
            print("Already completed",ROOT/"reports"/job.name/"RESULTS.md")
            return
        try:
            stage("verify controls")
            controls(job)
            from training.prepare_urduspeech import prepare
            if not args.smoke:
                stage("download and checksum verification")
                download()
            stage("prepare and validate")
            manifest = prepare(args.smoke)
            if args.prepare_only:
                plan = protocol(job, manifest, args.smoke)
                stats = read(manifest.parent/"stats.json")
                print(json.dumps(dict(config=plan, prepared=stats),indent=2))
                if not args.smoke:
                    report = ROOT/"reports/data/URDUSPEECH_A3_001.json"
                    freeze(report, dict(source=read(CACHE/"verified.json"),
                                        data=stats, config=plan))
                stage("prepared", updates=plan["max_steps"], interval=plan["eval_steps"])
                return
            stage("train or resume")
            try:
                out = train(job,manifest,args.smoke)
            except subprocess.CalledProcessError as exc:
                if exc.returncode not in (3221225477, -1073741819):
                    raise
                stage("recover after Windows access violation")
                out = train(job,manifest,args.smoke)
            freeze(job/"model.json",dict(checkpoint=relative(out)))
            stage("export")
            export(job,out)
            stage("compare and report")
            invoke(APP,"training.run_a3","--evaluate",*(["--smoke"] if args.smoke else []))
            stage("complete",report=f"reports/{job.name}/RESULTS.md")
        except BaseException as error:
            stage("interrupted",error=str(error))
            raise


if __name__ == "__main__":
    main()

