import json
import math
import time
from pathlib import Path


def save_json(path, value):
    temporary = Path(str(path)+".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str)+"\n", encoding="utf-8")
    temporary.replace(path)


def progress_callback(output):
    from transformers import TrainerCallback
    class Progress(TrainerCallback):
        def record(self, kind, state, **values):
            event = dict(event=kind, step=state.global_step, max_steps=state.max_steps,
                         epoch=state.epoch, unix_time=time.time(), **values)
            with (output/"training_events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, default=str)+"\n")
            save_json(output/"progress.json", event)
        def on_train_begin(self, args, state, control, **kwargs):
            self.record("train_begin", state)
        def on_log(self, args, state, control, logs=None, **kwargs):
            self.record("log", state, metrics=logs or {})
            for key in ("loss", "grad_norm"):
                if logs and key in logs and not math.isfinite(float(logs[key])):
                    raise RuntimeError(f"Non-finite training {key}; stopping instead of hiding it")
        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            self.record("evaluate", state, metrics=metrics or {})
        def on_save(self, args, state, control, **kwargs):
            self.record("checkpoint", state, checkpoint=str(output/f"checkpoint-{state.global_step}"))
        def on_train_end(self, args, state, control, **kwargs):
            self.record("train_end", state, best_checkpoint=state.best_model_checkpoint, best_metric=state.best_metric)
    return Progress()
