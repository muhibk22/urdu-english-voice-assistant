"""Run scripted multi-turn text scenarios through the real Dialogue (retrieval + fixed LLM).

Checks per turn: whether the expected passage was retrieved using the conversation history
(follow-up and correction resolution), whether unsupported turns produce an explicit
abstention, and whether the reply uses the user's script. History is reset between
scenarios and the reset is verified.
"""
import argparse
import json
import time

from common.paths import project_path
from dl_voice_agent.config import Settings
from dl_voice_agent.dialogue import Dialogue
from dl_voice_agent.providers import TextProvider
from dl_voice_agent.retrieval import Retriever
from evaluation.rag.rag_auto_score import abstained


def script_of(text):
    arabic = sum(1 for c in text if "؀" <= c <= "ۿ" or "ݐ" <= c <= "ݿ")
    latin = sum(1 for c in text if c.isascii() and c.isalpha())
    return "urdu" if arabic >= latin else "latin"


def run(dialogue, scenarios):
    results = []
    for scenario in scenarios:
        dialogue.reset()
        isolated = dialogue.history == []
        turns = []
        for number, turn in enumerate(scenario["turns"], 1):
            started = time.perf_counter()
            try:
                answer = dialogue.answer(turn["text"])
            except Exception as exc:
                turns.append(dict(turn=number, error=type(exc).__name__))
                continue
            retrieved = [p["chunk_id"] for p in answer["passages"]]
            record = dict(turn=number, question=turn["text"], reply=answer["text"], retrieved=retrieved,
                          seconds=time.perf_counter()-started, abstained=abstained(answer["text"]),
                          reply_script=script_of(answer["text"]))
            if "expect_chunk" in turn:
                record["expected_chunk_retrieved"] = turn["expect_chunk"] in retrieved
            if turn.get("expect_abstain"):
                record["abstention_correct"] = record["abstained"]
            if "reply_script" in turn:
                record["script_matches"] = record["reply_script"] == turn["reply_script"]
            turns.append(record)
        results.append(dict(scenario_id=scenario["scenario_id"], history_reset_verified=isolated, turns=turns))
    return results


def summarize(results):
    turns = [t for s in results for t in s["turns"]]
    def rate(key):
        values = [t[key] for t in turns if key in t]
        return dict(passed=sum(values), total=len(values), rate=sum(values)/len(values) if values else None)
    followups = [t for s in results for t in s["turns"][1:] if "expected_chunk_retrieved" in t]
    return dict(scenarios=len(results), turns=len(turns), failures=sum("error" in t for t in turns),
                expected_passage_retrieved=rate("expected_chunk_retrieved"),
                follow_up_turns_expected_passage=dict(passed=sum(t["expected_chunk_retrieved"] for t in followups), total=len(followups)),
                unsupported_turns_abstained=rate("abstention_correct"), reply_in_user_script=rate("script_matches"),
                history_reset_verified=all(s["history_reset_verified"] for s in results),
                median_turn_seconds=sorted(t["seconds"] for t in turns if "seconds" in t)[len(turns)//2] if turns else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="knowledge/scenarios.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    settings = Settings.environment()
    retriever = Retriever(project_path(settings.corpus), project_path(settings.index))
    dialogue = Dialogue(TextProvider(settings.provider, settings.model), retriever, True, settings.threshold,
                        settings.history_turns, settings.top_k)
    scenarios = [json.loads(s) for s in project_path(args.scenarios).read_text(encoding="utf-8").splitlines() if s.strip()]
    results = run(dialogue, scenarios)
    report = dict(model=f"{settings.provider}:{settings.model}", summary=summarize(results), scenarios=results,
                  note="Automatic checks; abstention is pattern-based. Read the replies for the report.")
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
