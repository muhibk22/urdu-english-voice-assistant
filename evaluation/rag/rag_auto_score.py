"""Automatic, transparent proxies for the RAG versus no-RAG comparison.

Metrics (all reproducible from saved answers, no model judge):
- expected-fact recall on answerable questions (labelled fact groups in the question file)
- abstention: an explicit "cannot verify / not sure / check the official page" statement
- correct-unknown rate on unanswerable questions, over-abstention on answerable ones
- unverifiable-number rate: numbers in the answer that appear in neither the question nor the corpus
- citation validity and supporting-chunk citation (RAG only)
These are proxies. Blind human relevance and factuality ratings (score_answers.py) remain the reference.
"""
import argparse
from collections import defaultdict
import json
import re

from common.paths import project_path

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
ABSTAIN = [r"can(?:not|'t| not) (?:verify|confirm)", r"unable to (?:verify|confirm)", r"not able to (?:verify|confirm)",
           r"(?:do not|don't) have (?:verified|reliable|that|this|enough|specific)", r"not (?:sure|certain)",
           r"no (?:verified|reliable) information", r"(?:check|consult|visit|refer to) the (?:official|university)",
           r"تصدیق نہیں", r"معلومات نہیں", r"یقین نہیں", r"معلوم نہیں", r"سرکاری ویب", r"آفیشل", r"official (?:page|website|admissions)"]


def normalized(text):
    return text.translate(DIGITS).lower()


def abstained(text):
    lower = normalized(text)
    return any(re.search(pattern, lower) for pattern in ABSTAIN)


def fact_recall(text, groups):
    if not groups:
        return None
    lower = normalized(text)
    return sum(any(alt.lower() in lower for alt in group) for group in groups)/len(groups)


def numbers(text):
    return set(re.findall(r"\d+(?:\.\d+)?", normalized(text)))


def score(answers, key, questions, corpus_text):
    by_q = {q["question_id"]: q for q in questions}
    condition = {k["answer_id"]: k for k in key}
    corpus_numbers = numbers(corpus_text)
    rows = []
    for answer in answers:
        if "error" in answer:
            rows.append(dict(answer_id=answer["answer_id"], rag=condition[answer["answer_id"]]["rag"], failed=True))
            continue
        question = by_q[answer["question_id"]]
        text = answer["text"]
        recall = fact_recall(text, question.get("expected_facts", []))
        did_abstain = abstained(text)
        stray = numbers(text) - numbers(question["question"]) - corpus_numbers
        retrieved = {p["chunk_id"] for p in answer.get("passages", [])}
        cited = set(answer.get("cited_chunk_ids", []))
        rows.append(dict(answer_id=answer["answer_id"], question_id=question["question_id"], language=question["language"],
            answerable=question["answerable"], rag=answer["rag"], failed=False, fact_recall=recall, abstained=did_abstain,
            unverifiable_numbers=sorted(stray), cited=sorted(cited), invalid_citations=answer.get("invalid_citations", []),
            cites_support=bool(cited & set(question["supporting_chunk_ids"])) if question["answerable"] else None,
            support_retrieved=bool(retrieved & set(question["supporting_chunk_ids"])) if question["answerable"] else None))
    return rows


def summarize(rows):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[("rag" if r["rag"] else "no_rag", "all")].append(r)
        if not r["failed"]:
            groups[("rag" if r["rag"] else "no_rag", r["language"])].append(r)
    for (cond, lang), values in sorted(groups.items()):
        ok = [r for r in values if not r["failed"]]
        answerable = [r for r in ok if r["answerable"]]
        unknown = [r for r in ok if not r["answerable"]]
        mean = lambda xs: sum(xs)/len(xs) if xs else None
        # Fact recall exists only for questions with labelled expected_facts (the dev file has none).
        recalls = [r["fact_recall"] for r in answerable if r["fact_recall"] is not None]
        out[f"{cond}|{lang}"] = dict(
            answers=len(values), failures=sum(r["failed"] for r in values),
            answerable=len(answerable), unanswerable=len(unknown), fact_labelled=len(recalls),
            mean_fact_recall=mean(recalls),
            full_fact_recall_rate=mean([x == 1 for x in recalls]),
            correct_unknown_rate=mean([r["abstained"] for r in unknown]),
            over_abstention_rate=mean([r["abstained"] and not r["fact_recall"] for r in answerable]),
            answers_with_unverifiable_numbers=mean([bool(r["unverifiable_numbers"]) for r in ok]),
            invalid_citation_answers=mean([bool(r["invalid_citations"]) for r in ok]) if cond == "rag" else None,
            cites_supporting_chunk=mean([r["cites_support"] for r in answerable]) if cond == "rag" else None,
            support_retrieved=mean([r["support_retrieved"] for r in answerable]) if cond == "rag" else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers", required=True, help="reports/raw/<run> from evaluate_answers")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--corpus", default="knowledge/passages.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    folder = project_path(args.answers)
    answers = [json.loads(s) for s in (folder/"answers.jsonl").read_text(encoding="utf-8").splitlines() if s.strip()]
    key = json.loads((folder/"condition_key.json").read_text(encoding="utf-8"))
    questions = [json.loads(s) for s in project_path(args.questions).read_text(encoding="utf-8").splitlines() if s.strip()]
    corpus = project_path(args.corpus).read_text(encoding="utf-8-sig")
    rows = score(answers, key, questions, corpus)
    report = dict(source=args.answers, questions=args.questions, summary=summarize(rows), records=rows,
                  note=__doc__.strip().splitlines()[0]+" Abstention and fact matching are pattern-based proxies.")
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
