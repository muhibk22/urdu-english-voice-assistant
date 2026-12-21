import json
import unittest

from dl_voice_agent.lab import (CARDS_PATH, LANES, load_cards, noise_reason, score, score_prefix, script_info,
                                stable_words, wrong_script)


class LabScoringTests(unittest.TestCase):
    REF = "Leeds Data Science BSc کا UCAS code کیا ہے؟"

    def test_devanagari_urdu_counts_as_substitutions_and_wrong_script(self):
        hyp = "Leeds data science BSc का UCAS कोड क्या है"
        result = score(self.REF, hyp)
        self.assertAlmostEqual(result["wer"], 4/9)
        self.assertEqual([t["op"] for t in result["alignment"]].count("sub"), 4)
        self.assertTrue(wrong_script(self.REF, hyp))
        self.assertIn("devanagari", script_info(hyp)["label"])

    def test_transliterated_english_is_scored_but_not_a_wrong_script(self):
        hyp = "لیڈز ڈیٹا سائنس بی ایس سی کا یو کاس کوڈ کیا ہے"
        result = score(self.REF, hyp)
        self.assertEqual((result["substitutions"], result["insertions"]), (6, 3))
        self.assertFalse(wrong_script(self.REF, hyp))

    def test_normalisation_ignores_case_and_punctuation(self):
        self.assertEqual(score(self.REF, "leeds data science bsc کا ucas code کیا ہے")["wer"], 0.0)

    def test_empty_hypothesis_is_all_deletions(self):
        result = score(self.REF, "")
        self.assertEqual((result["wer"], result["deletions"]), (1.0, 9))

    def test_urdu_written_for_an_english_card_is_a_wrong_script(self):
        self.assertTrue(wrong_script("What about the IELTS requirement?", "واٹ اباؤٹ دی آئیلٹس"))
        self.assertFalse(wrong_script("", "Hello there"))

    def test_stable_words_is_the_agreed_prefix(self):
        self.assertEqual(stable_words("مانچسٹر کے بی", "مانچسٹر کے بی ایس سی"), 3)
        self.assertEqual(stable_words("Hello, world", "hello world again"), 2)
        self.assertEqual(stable_words("one two", "three"), 0)


class LiveScoreAndNoiseTests(unittest.TestCase):
    REF = "What about the IELTS requirement for the same course?"

    def test_words_not_yet_spoken_are_not_errors(self):
        live = score_prefix(self.REF, "What about the")
        self.assertEqual((live["wer"], live["heard"], live["total"]), (0.0, 3, 9))

    def test_errors_so_far_are_counted(self):
        live = score_prefix(self.REF, "What about the yields requirement")
        self.assertEqual((live["errors"], live["heard"]), (1, 5))
        self.assertAlmostEqual(live["wer"], 0.2)

    def test_nothing_heard_yet(self):
        self.assertIsNone(score_prefix(self.REF, "")["wer"])

    def test_noise_is_ignored(self):
        self.assertIn("too short", noise_reason(0.2, ["What"], 0.5))
        self.assertEqual(noise_reason(1.2, ["", " . ", "ah"], 0.5), None)  # "ah" is a word
        self.assertEqual(noise_reason(1.2, ["", " . ", "!"], 0.5), "no words recognised")
        self.assertIsNone(noise_reason(1.2, ["", "مانچسٹر کے"], 0.5))


class LabConfigTests(unittest.TestCase):
    def test_three_auto_lanes(self):
        self.assertEqual((LANES[0].model, LANES[0].language), ("pretrained", None))
        self.assertEqual(len({l.key for l in LANES}), len(LANES))
        self.assertLessEqual(len(LANES), 4)

    def test_diagnostic_is_explicit(self):
        from dl_voice_agent.lab import diagnostic_language
        self.assertIsNone(diagnostic_language("auto"))
        self.assertEqual(diagnostic_language("diagnostic-ur"), "ur")
        self.assertEqual(diagnostic_language("diagnostic-en"), "en")
        with self.assertRaises(KeyError):
            diagnostic_language("ur")

    def test_cards_are_valid_and_balanced(self):
        cards = load_cards()
        self.assertEqual(len({c["id"] for c in cards}), len(cards))
        self.assertEqual(sorted({c["category"] for c in cards}), ["en", "mixed", "ur"])
        for card in cards:
            self.assertTrue(score(card["text"], card["text"])["wer"] == 0.0)
        json.loads(CARDS_PATH.read_text(encoding="utf-8"))


class GeminiThinkingTests(unittest.TestCase):
    def test_minimal_thinking_by_model_family(self):
        import os
        from unittest.mock import patch
        from google.genai import types
        from dl_voice_agent.providers import _gemini_thinking
        with patch.dict(os.environ, {"DL_GEMINI_THINKING": "minimal"}):
            self.assertEqual(_gemini_thinking("gemini-2.5-flash", types).thinking_budget, 0)
            self.assertEqual(str(_gemini_thinking("gemini-3.5-flash-lite", types).thinking_level).upper().split(".")[-1], "MINIMAL")
        with patch.dict(os.environ, {"DL_GEMINI_THINKING": "default"}):
            self.assertIsNone(_gemini_thinking("gemini-3.5-flash-lite", types))


if __name__ == "__main__":
    unittest.main()
