import json
from pathlib import Path
import tempfile
import unittest

from common.paths import ROOT
from dl_voice_agent.dialogue import Dialogue, messages_for
from dl_voice_agent.retrieval import Retriever, build_index
from evaluation.rag.evaluate_retrieval import evaluate
from evaluation.latency.summarize_latency import summarize
from training.split_data import assign_splits


class FakeProvider:
    model = "test-double-not-a-real-model"
    def __init__(self):
        self.calls = []
    def generate(self, messages):
        self.calls.append(messages)
        return "A test answer [one]"


class SemesterTests(unittest.TestCase):
    def test_splits_keep_speakers_sessions_and_parents_together(self):
        rows = [dict(utterance_id=str(i), speaker_id=f"s{i}", recording_session_id=f"r{i}") for i in range(6)]
        rows.append(dict(utterance_id="child", parent_utterance_id="0", speaker_id="child", recording_session_id="child"))
        result = assign_splits(rows, seed=4)
        allocation = {r["utterance_id"]: r["split"] for r in result}
        self.assertEqual(allocation["0"], allocation["child"])
        self.assertEqual(set(allocation.values()), {"train", "dev", "test"})
        self.assertEqual(assign_splits(rows, 4), result)

    def test_split_rejects_insufficient_independent_groups(self):
        with self.assertRaisesRegex(ValueError, "three independent"):
            assign_splits([dict(utterance_id="a", speaker_id="s", recording_session_id="r")])

    def test_dialogue_bounds_history_and_does_not_share_sessions(self):
        provider = FakeProvider()
        dialogue = Dialogue(provider, rag=False, history_turns=2)
        for _ in range(5):
            answer = dialogue.answer("What programme?")
        self.assertEqual(len(dialogue.history), 4)
        self.assertEqual(answer["invalid_citations"], ["one"])
        self.assertEqual(Dialogue(provider).history, [])
        dialogue.reset()
        self.assertEqual(dialogue.history, [])

    def test_ablation_changes_only_evidence(self):
        passage = dict(chunk_id="one", text="test", source_url="https://example.edu", university="Example",
                       programme="Computing", intake="2027", retrieved_date="2026-11-25")
        on = messages_for("Question", [], [passage], True)
        off = messages_for("Question", [], [passage], False)
        self.assertEqual(on[0], off[0])
        self.assertEqual(on[-1], off[-1])
        self.assertNotEqual(on[-2], off[-2])

    def test_retrieval_metadata_filter_and_stale_index(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            folder = Path(folder)
            corpus = folder/"corpus.jsonl"
            records = [dict(chunk_id="one", text="Computer science mathematics requirements", source_url="https://example.edu/admissions",
                university="Example", programme="Computing", intake="2027", retrieved_date="2026-11-25", topic="academic", verified=True),
                dict(chunk_id="two", text="History literature", source_url="https://example.edu/history", university="Other",
                programme="History", intake="2027", retrieved_date="2026-11-25", topic="academic", verified=True)]
            corpus.write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf-8")
            build_index(corpus, folder/"index", backend="lexical")
            retriever = Retriever(corpus, folder/"index")
            found = retriever.search("computer science mathematics", threshold=0, filters={"university": "Example"})
            self.assertEqual([r["chunk_id"] for r in found], ["one"])
            questions = [dict(question_id="q", question="computer science mathematics", language="en", answerable=True, supporting_chunk_ids=["one"])]
            self.assertEqual(evaluate(retriever, questions, threshold=0)["summary"]["overall"]["recall_at_k"], 1)
            corpus.write_text(corpus.read_text()+"\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale"):
                Retriever(corpus, folder/"index")

    def test_latency_rejects_pcm_proxy_and_retains_failures(self):
        with self.assertRaisesRegex(ValueError, "audible"):
            summarize([dict(status="ok", boundary="pcm")])
        result = summarize([dict(status="failed"), dict(status="ok", boundary="audible", warm=True, speech_end_s=1, first_audible_s=3)])
        self.assertEqual(result["p50_s"], 2)
        self.assertEqual(result["failures"], 1)


if __name__ == "__main__":
    unittest.main()
