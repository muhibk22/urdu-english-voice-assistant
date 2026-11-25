"""Shared preprocessing and decoding policy for baseline and fine-tuning."""
import numpy as np
import torch

from common.paths import project_path
from .prepare_data import read_wav


def audio_features(processor, audio):
    encoded = processor.feature_extractor(audio, sampling_rate=16000, return_attention_mask=True)
    return {"input_features": encoded.input_features[0], "attention_mask": encoded.attention_mask[0]}


def generation_policy(model, max_length=448):
    model.generation_config.language = None
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.generation_config.do_sample = False
    model.generation_config.num_beams = 1
    model.generation_config.return_timestamps = False
    model.generation_config.use_cache = True
    model.generation_config.max_length = max_length


class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, rows, processor):
        self.rows, self.processor = rows, processor
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        language = row.get("label_language") or ("en" if row["language_group"] == "en" else "ur")
        if language not in {"ur", "en"}:
            raise ValueError("label_language must be ur/en")
        self.processor.tokenizer.set_prefix_tokens(language=language, task="transcribe")
        return {**audio_features(self.processor, read_wav(project_path(row["audio_path"]))),
                "labels": self.processor.tokenizer(row["transcript"]).input_ids}


class SpeechCollator:
    def __init__(self, processor, decoder_start_token_id):
        self.processor, self.start = processor, decoder_start_token_id
    def __call__(self, features):
        batch = {"input_features": torch.tensor(np.stack([f["input_features"] for f in features])),
                 "attention_mask": torch.tensor(np.stack([f["attention_mask"] for f in features]))}
        labels = self.processor.tokenizer.pad([{"input_ids": f["labels"]} for f in features], return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels.attention_mask.ne(1), -100)
        if (ids[:, 0] == self.start).all().item():
            ids = ids[:, 1:]
        batch["labels"] = ids
        return batch
