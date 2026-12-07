"""Convert live voice-session event logs into per-turn latency records and a summary.

Boundary: VAD end-of-speech (user speaking -> listening) to the agent entering the speaking
state, which is when synthesized audio is handed to the output device ("playback_start").
This is the closest instrumented point to audible output; device buffering is not included.
The estimated acoustic end subtracts the configured Silero minimum silence.
"""
import argparse
from collections import defaultdict
import json

from common.paths import project_path
from evaluation.latency.summarize_latency import summarize


def turns_from_events(events):
    by_turn = defaultdict(dict)
    session = next((e for e in events if e["event"] == "session_start"), {})
    for event in events:
        turn = event.get("turn", 0)
        if turn <= 0:
            continue
        slot = by_turn[turn]
        kind = event["event"]
        if kind in ("speech_end_vad", "asr_complete", "retrieval_complete", "first_llm_chunk", "llm_complete",
                    "first_tts_frame", "playback_start", "barge_in", "generation_cancelled", "final_transcript") and kind not in slot:
            slot[kind] = event
    rows = []
    for number, slot in sorted(by_turn.items()):
        end, play = slot.get("speech_end_vad"), slot.get("playback_start")
        row = dict(turn=number, warm=number > 1, boundary="playback_start",
                   transcript=slot.get("final_transcript", {}).get("text"),
                   interrupted=("barge_in" in slot) or ("generation_cancelled" in slot))
        if not end or not play or play["wall_s"] < end["wall_s"]:
            row["status"] = "no_reply" if end else "incomplete"
            rows.append(row)
            continue
        row.update(status="ok", speech_end_s=end["wall_s"], first_audible_s=play["wall_s"],
                   estimated_acoustic_end_s=end.get("estimated_acoustic_end_wall_s"))
        for key in ("asr_complete", "retrieval_complete", "first_llm_chunk", "llm_complete", "first_tts_frame"):
            if key in slot:
                row[f"{key}_after_speech_end_s"] = slot[key]["wall_s"]-end["wall_s"]
        if "asr_complete" in slot:
            row["asr_decode_ms"] = slot["asr_complete"].get("decode_ms")
        rows.append(row)
    return session, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", default="data/sessions")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    all_rows, sessions = [], []
    for path in sorted(project_path(args.sessions).glob("*.jsonl")):
        events = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        session, rows = turns_from_events(events)
        if not session:
            continue  # logs from before turn telemetry existed
        sessions.append(dict(file=path.name, **{k: session.get(k) for k in ("asr_model", "llm", "rag", "vad")}))
        all_rows.extend(dict(session=path.name, **r) for r in rows)
    if not all_rows:
        raise SystemExit("No instrumented live turns found; run the voice console first")
    summary = summarize([r for r in all_rows if r["status"] == "ok"] + [dict(status=r["status"]) for r in all_rows if r["status"] != "ok"])
    stages = {}
    for key in ("asr_complete", "retrieval_complete", "first_llm_chunk", "llm_complete", "first_tts_frame"):
        values = sorted(r[f"{key}_after_speech_end_s"] for r in all_rows if r["status"] == "ok" and r["warm"] and f"{key}_after_speech_end_s" in r)
        if values:
            stages[key] = dict(p50=values[len(values)//2], count=len(values))
    report = dict(sessions=sessions, summary=summary, stage_offsets_after_speech_end_warm=stages,
                  interrupted_turns=sum(r["interrupted"] for r in all_rows), turns=all_rows, boundary_note=__doc__.strip().splitlines()[2])
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(dict(summary=summary, stages=stages), indent=2))


if __name__ == "__main__":
    main()
