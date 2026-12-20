import hashlib
import unittest
from training.prepare_urduspeech import split_for, prefix
from training.urduspeech_download import check


class UrduSpeechTest(unittest.TestCase):
    def test_script_dominance(self):
        self.assertEqual(prefix("UCAS personal statement \u06a9\u06cc\u0627", "mixed"), "en")
        self.assertEqual(prefix("UCAS \u06a9\u06cc\u0627", "mixed"), "ur")
        self.assertEqual(prefix("IELTS", "ur"), "ur")

    def test_speaker_groups(self):
        ids = [f"SPEAKER_{i:04}" for i in range(100)]
        dev = {i for i in ids if split_for(i) == "dev"}
        train = {i for i in reversed(ids) if split_for(i) == "train"}
        self.assertTrue(dev and train)
        self.assertEqual(len(dev | train), 100)
        self.assertFalse(train & dev)

    def test_pinned_downloads(self):
        data = b"example"
        for sha in [hashlib.sha256(data).hexdigest(), hashlib.sha1(b"blob 7\0example").hexdigest()]:
            self.assertTrue(check(data, 7, sha))
            self.assertFalse(check(b"invalid", 7, sha))
            self.assertFalse(check(data, 8, sha))
