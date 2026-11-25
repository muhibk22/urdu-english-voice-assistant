import json
import time


class EventLog:
    """Append-only JSONL events. Both clocks are stored: perf_counter for in-process
    intervals and wall-clock time.time() to align with LiveKit event timestamps."""

    def __init__(self, path, echo=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.echo = path, echo
        self.turn = 0

    def next_turn(self):
        self.turn += 1
        return self.turn

    def write(self, kind, **fields):
        record = dict(event=kind, turn=fields.pop("turn", self.turn), monotonic_s=time.perf_counter(),
                      wall_s=fields.pop("wall_s", time.time()), **fields)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str)+"\n")
        if self.echo:
            show = {k: v for k, v in record.items() if k not in ("monotonic_s", "metrics")}
            print("[demo]", json.dumps(show, ensure_ascii=False, default=str), flush=True)
