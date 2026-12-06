"""Compare saved ASR prediction runs: per language/condition tables, paired bootstrap, export parity.

Reads only saved predictions.jsonl files; it performs no decoding.
"""
import argparse
from collections import defaultdict
import json
import random

from common.paths import project_path
from evaluation.normalize_text import normalize


def load_predictions(directory):
    rows = {}
    for line in (project_path(directory)/"predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if "error" in row:
            raise ValueError(f"{directory} contains failed clips; do not compare incomplete runs")
        rows[row["utterance_id"]] = row
    return rows


def edits(row):
    import jiwer
    ref, hyp = normalize(row["transcript"]), normalize(row["hypothesis"])
    words = jiwer.process_words(ref, hyp)
    chars = jiwer.process_characters(ref, hyp)
    return dict(w_err=words.substitutions+words.deletions+words.insertions, w_ref=words.hits+words.substitutions+words.deletions,
                c_err=chars.substitutions+chars.deletions+chars.insertions, c_ref=chars.hits+chars.substitutions+chars.deletions,
                exact=ref == hyp, hyp=hyp)


def group_key(row):
    return row["language_group"], row.get("condition", "original")


def cluster(row):
    """Noisy variants and their clean parent are one resampling unit."""
    return row.get("parent_utterance_id") or row["utterance_id"]


def table(runs):
    result = {}
    for name, rows in runs.items():
        groups = defaultdict(lambda: dict(w_err=0, w_ref=0, c_err=0, c_ref=0, n=0))
        for row in rows.values():
            e = row["_e"]
            for key in (group_key(row), ("all", row.get("condition", "original"))):
                g = groups[key]
                for field in ("w_err", "w_ref", "c_err", "c_ref"):
                    g[field] += e[field]
                g["n"] += 1
        result[name] = {f"{k[0]}|{k[1]}": dict(clips=g["n"], wer=g["w_err"]/g["w_ref"], cer=g["c_err"]/g["c_ref"],
                        word_edits=g["w_err"], reference_words=g["w_ref"]) for k, g in groups.items()}
    return result


def bootstrap(reference, candidate, resamples=2000, seed=0):
    shared = sorted(set(reference) & set(candidate))
    out = {}
    keys = defaultdict(lambda: defaultdict(list))
    for uid in shared:
        row = reference[uid]
        for key in (group_key(row), ("all", row.get("condition", "original"))):
            keys[key][cluster(row)].append(uid)
    rng = random.Random(seed)
    for key, clusters in keys.items():
        units = list(clusters.values())
        def delta(sample):
            ref_words = sum(reference[u]["_e"]["w_ref"] for unit in sample for u in unit)
            diff = sum(candidate[u]["_e"]["w_err"]-reference[u]["_e"]["w_err"] for unit in sample for u in unit)
            return 100*diff/ref_words
        point = delta(units)
        draws = sorted(delta([units[rng.randrange(len(units))] for _ in units]) for _ in range(resamples))
        out[f"{key[0]}|{key[1]}"] = dict(delta_wer_pp=point, ci95=[draws[int(.025*resamples)], draws[int(.975*resamples)-1]],
                                         resampling_units=len(units))
    return out


def parity(a, b):
    shared = sorted(set(a) & set(b))
    if not shared:
        raise ValueError("No shared clips")
    def rate(rows):
        return sum(rows[u]["_e"]["w_err"] for u in shared)/sum(rows[u]["_e"]["w_ref"] for u in shared)
    same = sum(a[u]["_e"]["hyp"] == b[u]["_e"]["hyp"] for u in shared)
    return dict(clips=len(shared), wer_a=rate(a), wer_b=rate(b), wer_difference_pp=100*(rate(b)-rate(a)),
                identical_normalized_hypotheses=same, identical_rate=same/len(shared))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, help="name=reports/raw/<directory>")
    parser.add_argument("--reference", help="Run name used as the bootstrap baseline")
    parser.add_argument("--parity", help="nameA,nameB: export/backend parity on shared clips")
    parser.add_argument("--output", required=True, help="Output JSON under reports/")
    args = parser.parse_args()
    runs = {}
    for item in args.run:
        name, directory = item.split("=", 1)
        rows = load_predictions(directory)
        for row in rows.values():
            row["_e"] = edits(row)
        runs[name] = rows
    report = dict(runs={n: a.split("=", 1)[1] for n, a in zip(runs, args.run)}, table=table(runs),
                  note="Normalized corpus WER/CER. Bootstrap resamples clean parents (with their noisy variants) at utterance level; FLEURS has no speaker IDs, so intervals are optimistic.")
    if args.reference:
        report["bootstrap_vs_"+args.reference] = {n: bootstrap(runs[args.reference], r) for n, r in runs.items() if n != args.reference}
    if args.parity:
        first, second = args.parity.split(",")
        report["parity"] = parity(runs[first], runs[second])
    target = project_path(args.output)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report.get("parity") or {k: v.get("all|original") or v for k, v in report["table"].items()}, indent=2, default=str))


if __name__ == "__main__":
    main()
