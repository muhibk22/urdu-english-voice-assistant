"""Audit completed FLEURS baseline/selected predictions and summarize a clean run."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
import statistics
import unicodedata

import jiwer

from common.paths import ROOT, digest, project_path
from evaluation.asr.evaluate_asr import score, summarize
from evaluation.normalize_text import normalize


def dominant_script(text):
    counts = Counter()
    for character in text:
        if unicodedata.category(character).startswith("L"):
            name = unicodedata.name(character, "")
            for script in ("ARABIC", "DEVANAGARI", "LATIN"):
                if script in name:
                    counts[script] += 1
                    break
    return counts.most_common(1)[0][0] if counts else "OTHER_OR_EMPTY"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    job = project_path("runs/"+args.run_id)
    status = json.loads((job/"status.json").read_text(encoding="utf-8-sig"))
    if status["stage"] != "complete":
        raise ValueError("Only completed runs can be analyzed by this command")
    config_path = project_path(status["config"])
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if digest(config_path) != status["config_sha256"] or digest(project_path(config["manifest"])) != config["expected_manifest_sha256"]:
        raise ValueError("Frozen configuration/manifest changed")
    output = project_path(config["output"])
    state = json.loads((output/"trainer_state.json").read_text())
    data, metadata, summaries = {}, {}, {}
    for kind in ("a0", "a1"):
        folder = ROOT/"reports/raw/asr"/(args.run_id+"-"+kind+"-dev")
        rows = [json.loads(line) for line in (folder/"predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        metadata[kind] = json.loads((folder/"run.json").read_text())
        summaries[kind] = json.loads((folder/"summary.json").read_text())
        if summaries[kind]["status"] != "complete" or summaries[kind]["failures"] or len(rows) != summaries[kind]["selected"]:
            raise ValueError("Incomplete predictions")
        if summarize(rows) != summaries[kind]["groups"]:
            raise ValueError("Saved prediction scores do not reproduce")
        data[kind] = {row["utterance_id"]: row for row in rows}
        if len(data[kind]) != len(rows):
            raise ValueError("Duplicate prediction IDs")
    if data["a0"].keys() != data["a1"].keys():
        raise ValueError("Baseline and selected model used different examples")
    for key in ("config", "manifest_sha256", "split", "parameter_dtype", "compute", "generation", "versions", "device", "hardware"):
        if metadata["a0"][key] != metadata["a1"][key]:
            raise ValueError("Evaluation setting differs: "+key)
    from transformers import WhisperTokenizerFast
    tokenizer = WhisperTokenizerFast.from_pretrained(metadata["a1"]["model_directory"], local_files_only=True)
    for row in data["a1"].values():
        tokenizer.set_prefix_tokens(language=row["language_group"], task="transcribe")
        decoded = tokenizer.decode(tokenizer(row["transcript"]).input_ids, skip_special_tokens=True)
        if normalize(decoded) != normalize(row["transcript"]):
            raise ValueError("Trainer label round-trip changes normalized reference text")
    paired = {group: Counter() for group in ("overall", "ur", "en")}
    scripts = {kind: {language: Counter() for language in ("ur", "en")} for kind in ("a0", "a1")}
    for uid, original in data["a0"].items():
        selected = data["a1"][uid]
        for key in ("audio_sha256", "transcript", "language_group", "split", "duration_s"):
            if original[key] != selected[key]:
                raise ValueError("Paired reference/input differs: "+key)
        edits = []
        for kind, row in (("a0", original), ("a1", selected)):
            words = jiwer.process_words(normalize(row["transcript"]), normalize(row["hypothesis"]))
            edits.append(words.substitutions+words.deletions+words.insertions)
            scripts[kind][row["language_group"]][dominant_script(row["hypothesis"])] += 1
        for group in ("overall", original["language_group"]):
            paired[group]["improved" if edits[1]<edits[0] else "worsened" if edits[1]>edits[0] else "unchanged"] += 1
            paired[group]["baseline_exact"] += edits[0] == 0
            paired[group]["selected_exact"] += edits[1] == 0
    comparisons = {}
    script_subgroups = {}
    for script in ("ARABIC", "DEVANAGARI"):
        ids = [uid for uid, row in data["a0"].items() if row["language_group"] == "ur" and dominant_script(row["hypothesis"]) == script]
        if ids:
            script_subgroups[script] = dict(utterances=len(ids), baseline=score([data["a0"][uid] for uid in ids], True),
                selected=score([data["a1"][uid] for uid in ids], True))
    for group in ("overall", "language_group:ur", "language_group:en"):
        a = summaries["a0"]["groups"][group]
        b = summaries["a1"]["groups"][group]
        comparisons[group] = {"baseline": a, "selected": b,
            "relative_normalized_reduction": {metric: 1-b["normalized"][metric]["rate"]/a["normalized"][metric]["rate"] for metric in ("wer", "cer")}}
    events = [json.loads(line) for line in (output/"training_events.jsonl").read_text().splitlines()]
    training = [event for event in events if event["event"] == "log" and "loss" in event.get("metrics", {})]
    if not all(math.isfinite(event["metrics"]["loss"]) for event in training):
        raise ValueError("Non-finite training loss")
    evaluations = [row for row in state["log_history"] if "eval_wer" in row]
    runtime = next(row for row in state["log_history"] if "train_runtime" in row)
    scheduled_seconds = sum(row["eval_runtime"] for row in evaluations)
    weights = project_path(metadata["a1"]["model_directory"])/"model.safetensors"
    best_weights = project_path(state["best_model_checkpoint"])/"model.safetensors"
    selected_sha = digest(weights)
    if selected_sha != digest(best_weights) or selected_sha != metadata["a1"]["weights_sha256"]:
        raise ValueError("Selected weights do not match the best saved checkpoint")
    post_training = json.loads((output/"evaluation.json").read_text())
    result = dict(run_id=args.run_id, status="complete", audit=dict(config_manifest_checksums_match=True,
        paired_inputs_and_settings_match=True, all_prediction_scores_reproduced=True, all_training_losses_finite=True,
        normalized_label_roundtrips_match=True,
        selected_weights_match_best_checkpoint=True, selected_weights_sha256=selected_sha), config=config,
        steps=state["global_step"], epochs=state["epoch"], best_step=state["best_global_step"],
        best_development_wer=state["best_metric"], evaluations=evaluations,
        relative_comparisons=comparisons, paired_clip_edits=paired, dominant_prediction_scripts=scripts,
        urdu_grouped_by_baseline_prediction_script=script_subgroups,
        training_loss=dict(first_50_mean=statistics.mean(e["metrics"]["loss"] for e in training[:50]),
            last_50_mean=statistics.mean(e["metrics"]["loss"] for e in training[-50:]), overall=runtime["train_loss"]),
        early_stopping=state["stateful_callbacks"].get("EarlyStoppingCallback"),
        timing=dict(total_wall_seconds=(datetime.fromisoformat(status["updated"])-datetime.fromisoformat(status["started"])).total_seconds(),
            training_loop_including_evaluations_seconds=runtime["train_runtime"],
            scheduled_evaluation_seconds=scheduled_seconds,
            training_loop_other_seconds=runtime["train_runtime"]-scheduled_seconds,
            scheduled_evaluation_fraction=scheduled_seconds/runtime["train_runtime"],
            baseline_seconds=summaries["a0"]["elapsed_seconds"], selected_standalone_seconds=summaries["a1"]["elapsed_seconds"],
            reloaded_trainer_evaluation_seconds=post_training["eval_runtime"]),
        reproducibility=dict(trainer_selected_wer=post_training["eval_wer"], standalone_selected_wer=summaries["a1"]["groups"]["overall"]["normalized"]["wer"]["rate"],
            standalone_minus_trainer_word_edits=(summaries["a1"]["groups"]["overall"]["normalized"]["wer"]["rate"]-post_training["eval_wer"])*summaries["a1"]["groups"]["overall"]["normalized"]["wer"]["reference_count"]),
        test_split_evaluated=False, note="Development analysis only; unknown speaker IDs prevent independent local speaker verification or speaker-group confidence intervals")
    destination = ROOT/"reports"/args.run_id/(args.run_id.upper().replace("-", "_")+"_ANALYSIS.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("relative_comparisons", "evaluations", "config")}, indent=2))


if __name__ == "__main__":
    main()
