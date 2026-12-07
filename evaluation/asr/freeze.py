"""Freeze models, decoding and normalization before any held-out decoding.

The freeze record is written once. Held-out evaluation refuses models that are not in it.
"""
import argparse
from datetime import datetime, timezone
import json

from common.paths import digest, project_path
from evaluation.normalize_text import VERSION


def write_freeze(path, models, selection_note, test_manifests):
    if path.exists():
        raise FileExistsError(f"{path} already exists; a freeze is written once")
    record = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), normalization=VERSION,
        decoding=dict(backend="transformers", greedy=True, num_beams=1, max_length=448, task="transcribe"),
        models={name: dict(directory=directory, weights_sha256=digest(project_path(directory)/"model.safetensors"),
                           language_policies=policies) for name, (directory, policies) in models.items()},
        test_manifests={name: dict(path=p, sha256=digest(project_path(p))) for name, p in test_manifests.items()},
        selection=selection_note,
        rule="No model, checkpoint, decoding setting or normalization may change after this record. Test results are reported as obtained.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    return record


def verify_model(path, weights_sha256, language_policy, manifest_sha256=None):
    record = json.loads(path.read_text(encoding="utf-8"))
    if manifest_sha256 is not None and manifest_sha256 not in {m["sha256"] for m in record["test_manifests"].values()}:
        raise ValueError("Evaluation manifest is not in the freeze record; held-out decoding refused")
    for entry in record["models"].values():
        if entry["weights_sha256"] == weights_sha256 and language_policy in entry["language_policies"]:
            return True
    raise ValueError("Model or language policy is not in the freeze record; held-out decoding refused")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/asr/FINAL_FREEZE.json")
    parser.add_argument("--model", action="append", required=True, help="name=directory=policy[,policy]")
    parser.add_argument("--test-manifest", action="append", default=[], help="name=path")
    parser.add_argument("--selection-note", required=True)
    args = parser.parse_args()
    models = {}
    for item in args.model:
        name, directory, policies = item.split("=", 2)
        models[name] = (directory, policies.split(","))
    manifests = dict(item.split("=", 1) for item in args.test_manifest)
    print(json.dumps(write_freeze(project_path(args.output), models, args.selection_note, manifests), indent=2))


if __name__ == "__main__":
    main()
