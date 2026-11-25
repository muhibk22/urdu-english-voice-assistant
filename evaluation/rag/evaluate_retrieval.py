import argparse
from collections import defaultdict
import json

from common.paths import project_path
from dl_voice_agent.retrieval import Retriever
from common.paths import digest


def evaluate(retriever, questions, k=3, threshold=0.75):
    records = []
    for q in questions:
        if not isinstance(q.get("answerable"), bool) or q["answerable"] != bool(q.get("supporting_chunk_ids")):
            raise ValueError("Answerability and supporting passage labels disagree")
        found = retriever.search(q["question"], k=k, threshold=threshold)
        ids = [r["chunk_id"] for r in found]
        expected = set(q["supporting_chunk_ids"])
        if not expected.issubset({r["chunk_id"] for r in retriever.rows}):
            raise ValueError("Question labels refer to missing knowledge chunks")
        relevant = [i+1 for i, cid in enumerate(ids) if cid in expected]
        records.append(dict(question_id=q["question_id"], language=q["language"], answerable=q["answerable"],
                            recall_at_k=len(expected.intersection(ids))/len(expected) if expected else None,
                            reciprocal_rank=1/min(relevant) if relevant else 0,
                            retrieved_ids=ids, any_evidence_returned=bool(ids)))
    groups = defaultdict(list)
    groups["overall"] = records
    for r in records:
        groups[r["language"]].append(r)
    summary = {}
    for key, values in groups.items():
        answerable = [r for r in values if r["answerable"]]
        unsupported = [r for r in values if not r["answerable"]]
        summary[key] = dict(total=len(values), answerable=len(answerable), unanswerable=len(unsupported),
            recall_at_k=sum(r["recall_at_k"] for r in answerable)/len(answerable) if answerable else None,
            mrr=sum(r["reciprocal_rank"] for r in answerable)/len(answerable) if answerable else None,
            unsupported_evidence_return_rate=sum(r["any_evidence_returned"] for r in unsupported)/len(unsupported) if unsupported else None)
    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description="Frozen labelled retrieval questions; no LLM required")
    parser.add_argument("--questions", default="knowledge/questions.dev.jsonl")
    parser.add_argument("--corpus", default="knowledge/passages.jsonl")
    parser.add_argument("--index", default="knowledge/index/e5-v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    questions_path = project_path(args.questions)
    questions = [json.loads(s) for s in questions_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    if len({q["question_id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs")
    retriever = Retriever(project_path(args.corpus), project_path(args.index))
    report = evaluate(retriever, questions, args.k, args.threshold)
    report["provenance"] = dict(question_sha256=digest(questions_path), index=retriever.metadata, threshold=args.threshold, k=args.k,
                                note="Development questions; not held-out factuality results")
    target = project_path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
