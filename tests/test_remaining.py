import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from common.paths import ROOT
from dl_voice_agent.dialogue import NO_RAG_RULES, RAG_RULES, SYSTEM, messages_for, spoken_text
from evaluation.asr import derived_sets, freeze
from evaluation.latency import session_latency
from evaluation.rag import rag_auto_score
from evaluation.latency.summarize_latency import summarize


class PromptTests(unittest.TestCase):
    def test_uncertainty_rule_is_shared_and_only_evidence_message_differs(self):
        passage = dict(chunk_id="one", text="t", source_url="https://e.edu", university="U", programme="P", intake="2027", retrieved_date="2026-11-25")
        on, off = messages_for("Q", [], [passage], True), messages_for("Q", [], [passage], False)
        self.assertIn("cannot verify", SYSTEM)
        self.assertNotIn("evidence", SYSTEM.lower().split("past assistant")[0].replace("not verified evidence", ""))
        self.assertEqual(on[0], off[0])
        self.assertTrue(on[-2]["content"].startswith(RAG_RULES))
        self.assertEqual(off[-2]["content"], NO_RAG_RULES)
        self.assertNotIn("e.edu", off[-2]["content"])

    def test_spoken_text_drops_citations_and_urls(self):
        self.assertEqual(spoken_text("IELTS 6.5 [man-cs-english] see https://x.y/z now"), "IELTS 6.5 see now")
        self.assertEqual(spoken_text("6.5 required. [man-cs-english, she-cs-english]"), "6.5 required.")

    def test_reply_language_follows_latest_message(self):
        from dl_voice_agent.dialogue import cited_ids, language_note
        self.assertIn("English only", language_note("What about IELTS?"))
        self.assertIn("Reply in Urdu script.", language_note("آئی ای ایل ٹی ایس کتنا چاہیے؟"))
        self.assertIn("mixes", language_note("Leeds کا UCAS code کیا ہے؟"))
        self.assertEqual(cited_ids("a [x-1] b [y-2, z-3]"), ["x-1", "y-2", "z-3"])


class DerivedSetTests(unittest.TestCase):
    def rows(self, split):
        out = []
        for i in range(4):
            out.append(dict(utterance_id=f"u{i}", split=split, language_group="ur", duration_s=10.0, transcript=f"urdu {i}", prompt_id=f"p{i}"))
            out.append(dict(utterance_id=f"e{i}", split=split, language_group="en", duration_s=12.0, transcript=f"english {i}", prompt_id=f"q{i}"))
        out.append(dict(utterance_id="long", split=split, language_group="en", duration_s=25.0, transcript="long", prompt_id="r"))
        out.append(dict(utterance_id="other", split="train", language_group="en", duration_s=1.0, transcript="x", prompt_id="s"))
        return out

    def test_pairs_stay_in_split_alternate_order_and_fit_30_seconds(self):
        pairs = derived_sets.pair_rows(self.rows("dev"), "dev")
        self.assertEqual(len(pairs), 4)
        for first, second in pairs:
            self.assertEqual({first["split"], second["split"]}, {"dev"})
            self.assertEqual({first["language_group"], second["language_group"]}, {"ur", "en"})
            self.assertLessEqual(first["duration_s"]+second["duration_s"]+0.3, 30)
        self.assertEqual([p[0]["language_group"] for p in pairs], ["ur", "en", "ur", "en"])
        self.assertEqual(pairs, derived_sets.pair_rows(self.rows("dev"), "dev"))

    def test_derived_validation_rejects_cross_split_or_edited_reference(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            path = Path(folder)/"a.wav"
            with wave.open(str(path), "wb") as handle:
                handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                handle.writeframes(np.zeros(16000, dtype="<i2").tobytes())
            frozen = [dict(utterance_id="u", split="test", language_group="ur", transcript="a"),
                      dict(utterance_id="e", split="test", language_group="en", transcript="b"),
                      dict(utterance_id="t", split="train", language_group="en", transcript="c")]
            from common.paths import digest
            row = dict(utterance_id="cs", source_dataset=derived_sets.SOURCE, language_group="mixed", split="test",
                       parent_utterance_ids=["u", "e"], transcript="a b", audio_path=path.relative_to(ROOT).as_posix(),
                       audio_sha256=digest(path), duration_s=1.0)
            self.assertEqual(derived_sets.validate_derived([row], frozen), [row])
            for change in ({"parent_utterance_ids": ["u", "t"]}, {"transcript": "a  b"}, {"audio_sha256": "0"*64}, {"duration_s": 2.0}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    derived_sets.validate_derived([{**row, **change}], frozen)


class RagScoringTests(unittest.TestCase):
    def test_abstention_fact_recall_and_unverifiable_numbers(self):
        self.assertTrue(rag_auto_score.abstained("I cannot verify that; please check the official admissions page."))
        self.assertTrue(rag_auto_score.abstained("میں اس کی تصدیق نہیں کر سکتی۔"))
        self.assertFalse(rag_auto_score.abstained("The UCAS code is G400."))
        self.assertEqual(rag_auto_score.fact_recall("Code G400, three years", [["g400"], ["3", "three"]]), 1)
        self.assertEqual(rag_auto_score.fact_recall("۳۷ پوائنٹس", [["37"]]), 1)
        questions = [dict(question_id="q", question="IB points?", language="en", answerable=True, supporting_chunk_ids=["c"], expected_facts=[["37"]])]
        answers = [dict(answer_id="a", question_id="q", text="You need 37 points and pay 9999 [c]", rag=True, passages=[{"chunk_id": "c"}], cited_chunk_ids=["c"], invalid_citations=[]),
                   dict(answer_id="b", question_id="q", rag=False, error="TimeoutError")]
        key = [dict(answer_id="a", rag=True), dict(answer_id="b", rag=False)]
        rows = rag_auto_score.score(answers, key, questions, "needs 37 points")
        self.assertEqual(rows[0]["unverifiable_numbers"], ["9999"])
        self.assertTrue(rows[0]["cites_support"])
        summary = rag_auto_score.summarize(rows)
        self.assertEqual(summary["no_rag|all"]["failures"], 1)
        self.assertEqual(summary["rag|all"]["mean_fact_recall"], 1)


class LatencyTests(unittest.TestCase):
    def test_turns_use_vad_end_and_playback_start(self):
        events = [dict(event="session_start", turn=0, asr_model="m", llm="x", rag=True, vad={}),
                  dict(event="playback_start", turn=0, wall_s=1.0),
                  dict(event="speech_start", turn=1, wall_s=2.0), dict(event="speech_end_vad", turn=1, wall_s=4.0, estimated_acoustic_end_wall_s=3.45),
                  dict(event="asr_complete", turn=1, wall_s=4.5, decode_ms=480), dict(event="playback_start", turn=1, wall_s=6.5),
                  dict(event="speech_start", turn=2, wall_s=8.0), dict(event="speech_end_vad", turn=2, wall_s=9.0),
                  dict(event="playback_start", turn=2, wall_s=10.0)]
        session, rows = session_latency.turns_from_events(events)
        self.assertEqual(session["asr_model"], "m")
        self.assertEqual([r["status"] for r in rows], ["ok", "ok"])
        self.assertAlmostEqual(rows[0]["first_audible_s"]-rows[0]["speech_end_s"], 2.5)
        self.assertAlmostEqual(rows[0]["asr_complete_after_speech_end_s"], 0.5)
        result = summarize(rows)
        self.assertEqual(result["boundary"], "playback_start")
        self.assertEqual(result["warmed_successes"], 1)
        with self.assertRaises(ValueError):
            summarize([rows[0], {**rows[1], "boundary": "audible"}])


class FreezeTests(unittest.TestCase):
    def test_freeze_is_written_once_and_guards_models(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            model = Path(folder)/"m"
            model.mkdir()
            (model/"model.safetensors").write_bytes(b"weights")
            manifest = Path(folder)/"t.jsonl"
            manifest.write_text("{}\n")
            record_path = Path(folder)/"freeze.json"
            rel = lambda p: p.relative_to(ROOT).as_posix()
            record = freeze.write_freeze(record_path, {"A": (rel(model), ["auto"])}, "note", {"clean": rel(manifest)})
            sha = record["models"]["A"]["weights_sha256"]
            self.assertTrue(freeze.verify_model(record_path, sha, "auto"))
            with self.assertRaises(ValueError):
                freeze.verify_model(record_path, sha, "hint")
            with self.assertRaises(ValueError):
                freeze.verify_model(record_path, "0"*64, "auto")
            with self.assertRaises(FileExistsError):
                freeze.write_freeze(record_path, {"A": (rel(model), ["auto"])}, "note", {})


class SelectionTests(unittest.TestCase):
    def test_selection_uses_dev_pooled_wer_and_reports_languages(self):
        from evaluation.asr import select_deployment
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            folder = Path(folder)
            candidates = []
            for name, wer in (("first", 0.2), ("second", 0.18)):
                (folder/name).mkdir()
                (folder/name/"model.safetensors").write_bytes(name.encode())
                group = lambda rate: {"normalized": {"wer": {"rate": rate}}}
                summary = dict(status="complete", split="dev", groups={"overall": group(wer), "language_group:ur": group(wer+.1), "language_group:en": group(wer-.1)})
                (folder/f"{name}.json").write_text(json.dumps(summary))
                rel = lambda p: p.relative_to(ROOT).as_posix()
                candidates.append(dict(name=name, checkpoint=rel(folder/name), dev_summary=rel(folder/f"{name}.json")))
            result = select_deployment.select(dict(rule="lowest", candidates=candidates))
            self.assertEqual(result["selected"], "second")
            self.assertFalse(result["test_results_used"])


if __name__ == "__main__":
    unittest.main()
