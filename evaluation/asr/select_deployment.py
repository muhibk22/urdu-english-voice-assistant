"""Apply the pre-registered checkpoint selection rule on development results only.

Rule (configs/selection_rule.json, written before A2 training): among the candidate fine-tuned
checkpoints, deploy the one with the lowest pooled normalized development WER; ties go to the
earlier-listed candidate. Per-language development WER is reported beside the decision so the
English/Urdu trade-off stays visible. Held-out test results are never read here.
"""
import argparse
import json

from common.paths import digest, project_path


def select(rule):
    candidates = []
    for candidate in rule["candidates"]:
        summary = json.loads(project_path(candidate["dev_summary"]).read_text(encoding="utf-8"))
        if summary.get("status") != "complete" or summary.get("split") not in (None, "dev"):
            raise ValueError(f"{candidate['name']}: development summary is incomplete or not dev")
        groups = summary["groups"]
        candidates.append(dict(name=candidate["name"], checkpoint=candidate["checkpoint"],
            dev_wer=groups["overall"]["normalized"]["wer"]["rate"],
            dev_wer_ur=groups["language_group:ur"]["normalized"]["wer"]["rate"],
            dev_wer_en=groups["language_group:en"]["normalized"]["wer"]["rate"],
            weights_sha256=digest(project_path(candidate["checkpoint"])/"model.safetensors")))
    chosen = min(candidates, key=lambda c: (round(c["dev_wer"], 6), [x["name"] for x in candidates].index(c["name"])))
    return dict(rule=rule["rule"], candidates=candidates, selected=chosen["name"], checkpoint=chosen["checkpoint"],
                weights_sha256=chosen["weights_sha256"], test_results_used=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rule", default="configs/selection_rule.json")
    parser.add_argument("--output", default="reports/asr/DEPLOYMENT_SELECTION.json")
    parser.add_argument("--record-export", nargs=2, metavar=("CT2_DIR", "PARITY_JSON"),
                        help="After export and parity: write models/asr-deploy/DEPLOYED.json")
    args = parser.parse_args()
    if args.record_export:
        selection = json.loads(project_path(args.output).read_text(encoding="utf-8"))
        ct2, parity = args.record_export
        parity_report = json.loads(project_path(parity).read_text(encoding="utf-8"))
        record = dict(selected=selection["selected"], checkpoint=selection["checkpoint"], weights_sha256=selection["weights_sha256"],
                      ct2_directory=ct2, ct2_model_sha256=digest(project_path(ct2)/"model.bin"), parity=parity_report.get("parity"))
        target = project_path("models/asr-deploy/DEPLOYED.json")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(json.dumps(record, indent=2))
        return
    rule = json.loads(project_path(args.rule).read_text(encoding="utf-8"))
    result = select(rule)
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
