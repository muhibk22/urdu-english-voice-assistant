import argparse
from collections import Counter
import json
import random

from common.paths import digest, project_path
from evaluation.asr.evaluate_asr import load_manifest


def assign_splits(rows, seed=42):
    if any(r.get("source_dataset") == "google/fleurs" for r in rows):
        raise ValueError("Preserve FLEURS published splits; source speaker IDs are unavailable")
    parent = {r["utterance_id"]: r["utterance_id"] for r in rows}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    for field in ("speaker_id", "recording_session_id"):
        seen = {}
        for row in rows:
            value = row[field]
            if value in seen:
                union(row["utterance_id"], seen[value])
            seen[value] = row["utterance_id"]
    for row in rows:
        ancestor = row.get("parent_utterance_id")
        if ancestor:
            if ancestor not in parent:
                raise ValueError("Augmented parent must be present when creating splits")
            union(row["utterance_id"], ancestor)
    groups = sorted({find(r["utterance_id"]) for r in rows})
    if len(groups) < 3:
        raise ValueError("Need at least three independent speaker/recording groups")
    random.Random(seed).shuffle(groups)
    count = max(1, round(len(groups)*0.2))
    allocation = {g: "dev" if i < count else "test" if i < 2*count else "train" for i, g in enumerate(groups)}
    return [{**r, "split": allocation[find(r["utterance_id"]) ]} for r in rows]


def main():
    parser = argparse.ArgumentParser(description="Assign whole speaker/recording/parent groups to frozen splits")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    source, target = project_path(args.manifest), project_path(args.output)
    rows = assign_splits(load_manifest(source), args.seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    report = {"seed": args.seed, "source_sha256": digest(source), "split_sha256": digest(target),
              "counts": dict(Counter(r["split"] for r in rows)), "language_counts": dict(Counter(f"{r['split']}:{r['language_group']}" for r in rows)),
              "prompt_overlap_note": "Speaker groups are isolated; inspect prompt IDs and reserve test-only prompts before final data freeze"}
    target.with_suffix(".split.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
