import argparse
import csv
import json

from common.paths import project_path


def main():
    parser = argparse.ArgumentParser(description="Aggregate completed human ratings without fabricating factuality")
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    key = {r["answer_id"]: r for r in json.loads(project_path(args.key).read_text(encoding="utf-8"))}
    groups = {False: [], True: []}
    seen = set()
    with project_path(args.ratings).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            identifier = row["answer_id"]
            if identifier not in key or identifier in seen:
                raise ValueError("Unknown or duplicate answer ID")
            seen.add(identifier)
            for field in ("supported_claims", "contradicted_claims", "unsupported_claims"):
                row[field] = int(row[field])
                if row[field] < 0:
                    raise ValueError("Negative claim count")
            row["relevance_1_to_5"] = int(row["relevance_1_to_5"])
            if not 1 <= row["relevance_1_to_5"] <= 5 or not row["reviewer_code"].strip():
                raise ValueError("Rating/reviewer missing or invalid")
            for field in ("abstained", "correct_abstention"):
                if row[field] not in {"0", "1"}:
                    raise ValueError("Abstention fields must be 0 or 1")
                row[field] = int(row[field])
            groups[key[identifier]["rag"]].append({**row, **key[identifier]})
    if seen != set(key):
        raise ValueError("Every paired answer must have a completed rating")
    report = {}
    for rag, rows in groups.items():
        if not rows:
            raise ValueError("Both RAG conditions are required")
        total = sum(r[f] for r in rows for f in ("supported_claims", "contradicted_claims", "unsupported_claims"))
        unsupported_questions = [r for r in rows if not r["answerable"]]
        answerable = [r for r in rows if r["answerable"]]
        report["rag" if rag else "no_rag"] = dict(answers=len(rows), factual_claims=total,
            supported_claim_rate=sum(r["supported_claims"] for r in rows)/total if total else None,
            mean_relevance=sum(r["relevance_1_to_5"] for r in rows)/len(rows),
            correct_unknown_rate=sum(r["correct_abstention"] for r in unsupported_questions)/len(unsupported_questions) if unsupported_questions else None,
            over_abstention_rate=sum(r["abstained"] for r in answerable)/len(answerable) if answerable else None)
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
