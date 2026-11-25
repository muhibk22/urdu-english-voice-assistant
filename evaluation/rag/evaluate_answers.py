"""Collect paired fixed-model answers and prepare a blinded human rating sheet."""
import argparse
import csv
from dataclasses import replace
import json
import random
from uuid import uuid4

from common.paths import ROOT, project_path
from dl_voice_agent.config import Settings
from dl_voice_agent.dialogue import Dialogue
from dl_voice_agent.providers import TextProvider
from dl_voice_agent.retrieval import Retriever
from common.paths import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="knowledge/questions.dev.jsonl")
    parser.add_argument("--output", required=True, help="New directory below reports/raw/")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    settings = Settings.environment()
    provider = TextProvider(settings.provider, settings.model)
    source, output = project_path(args.questions), project_path(args.output)
    if not output.is_relative_to(ROOT/"reports/raw"):
        parser.error("Detailed answers must remain under reports/raw/")
    questions = [json.loads(s) for s in source.read_text(encoding="utf-8").splitlines() if s.strip()]
    retriever = Retriever(project_path(settings.corpus), project_path(settings.index))
    output.mkdir(parents=True, exist_ok=False)
    jobs = [(q, rag) for q in questions for rag in (False, True)]
    random.Random(args.seed).shuffle(jobs)
    ratings, mapping = [], []
    failures = 0
    with (output/"answers.jsonl").open("w", encoding="utf-8") as handle:
        for question, rag in jobs:
            identifier = uuid4().hex
            dialogue = Dialogue(provider, retriever if rag else None, rag, settings.threshold)
            dialogue.history = question.get("history", [])
            try:
                answer = dialogue.answer(question["question"])
                ratings.append(dict(answer_id=identifier, question=question["question"], answer=answer["text"],
                    supported_claims="", contradicted_claims="", unsupported_claims="", relevance_1_to_5="",
                    abstained="", correct_abstention="", reviewer_code=""))
                record = dict(answer_id=identifier, question_id=question["question_id"], **answer)
            except Exception as exc:
                failures += 1
                record = dict(answer_id=identifier, question_id=question["question_id"], rag=rag, error=type(exc).__name__)
            mapping.append(dict(answer_id=identifier, question_id=question["question_id"], rag=rag, answerable=question["answerable"]))
            handle.write(json.dumps(record, ensure_ascii=False)+"\n")
            handle.flush()
    if ratings:
        with (output/"blind_ratings.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(ratings[0]))
            writer.writeheader()
            writer.writerows(ratings)
    (output/"condition_key.json").write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    metadata = dict(status="incomplete" if failures else "complete", failed=failures, model=settings.model,
        provider=settings.provider, settings=replace(settings).__dict__, seed=args.seed,
        questions_sha256=digest(source), knowledge=retriever.metadata, instructions="Same system instructions and history in both conditions; only evidence changes")
    (output/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(ratings)} answers; failures={failures}. Human factuality ratings still required.")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
