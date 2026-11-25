import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from common.paths import ROOT
from training.whisper_data import SpeechCollator, generation_policy
from training.progress import progress_callback


class FakeTokenizer:
    def pad(self, rows, return_tensors):
        size = max(len(row["input_ids"]) for row in rows)
        ids = [r["input_ids"]+[50257]*(size-len(r["input_ids"])) for r in rows]
        masks = [[1]*len(r["input_ids"])+[0]*(size-len(r["input_ids"])) for r in rows]
        class Batch(dict):
            @property
            def attention_mask(self):
                return self["attention_mask"]
        return Batch(input_ids=torch.tensor(ids), attention_mask=torch.tensor(masks))


class WhisperTrainingTests(unittest.TestCase):
    def test_labels_remove_start_mask_only_padding_and_keep_eos(self):
        collator = SpeechCollator(SimpleNamespace(tokenizer=FakeTokenizer()), 50258)
        features = [dict(input_features=np.zeros((80, 3000), dtype=np.float32), attention_mask=np.ones(3000, dtype=np.int32), labels=[50258,50259,4,50257]),
                    dict(input_features=np.zeros((80, 3000), dtype=np.float32), attention_mask=np.zeros(3000, dtype=np.int32), labels=[50258,50290,5,6,50257])]
        batch = collator(features)
        self.assertEqual(batch["labels"].tolist(), [[50259,4,50257,-100],[50290,5,6,50257]])
        self.assertEqual(tuple(batch["attention_mask"].shape), (2,3000))
        self.assertEqual(batch["attention_mask"][1].sum().item(), 0)

    def test_shared_generation_is_greedy_and_does_not_force_reference_language(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(language="ur", forced_decoder_ids=[1]))
        generation_policy(model, 448)
        self.assertIsNone(model.generation_config.language)
        self.assertIsNone(model.generation_config.forced_decoder_ids)
        self.assertFalse(model.generation_config.do_sample)
        self.assertEqual(model.generation_config.num_beams, 1)
        self.assertTrue(model.generation_config.use_cache)

    def test_progress_persists_actual_optimizer_step(self):
        (ROOT/"data").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/"data") as folder:
            output = Path(folder)
            callback = progress_callback(output)
            state = SimpleNamespace(global_step=7, max_steps=500, epoch=0.1)
            callback.on_log(None, state, None, logs={"loss": 1.5})
            result = json.loads((output/"progress.json").read_text())
            self.assertEqual(result["step"], 7)
            self.assertEqual(result["metrics"]["loss"], 1.5)


if __name__ == "__main__":
    unittest.main()
