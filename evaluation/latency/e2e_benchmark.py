"""End-to-end pipeline benchmark without a microphone: spoken question -> ASR -> retrieval -> LLM -> TTS.

Input speech is either synthesized from the held-out questions with the project's Piper voices
(default; synthetic speech, stated as such) or a reviewed recorded manifest (--audio-manifest).
For every question it measures stage times on one machine with perf_counter, transcribes with the
deployed ASR model using the application's language policy, answers with the fixed LLM, and
renders the spoken reply. It also re-runs retrieval on the reference text to measure how ASR
errors propagate into retrieval. Times exclude VAD endpointing and audio-device latency;
the configured end-of-speech silence is reported separately as an estimated endpointing delay.
"""
import argparse
import json
import os
import statistics
import time

import numpy as np

from common.paths import ROOT, project_path
from dl_voice_agent.config import Settings, default_asr_model
from dl_voice_agent.dialogue import Dialogue, spoken_text
from dl_voice_agent.providers import TextProvider
from dl_voice_agent.retrieval import Retriever
from evaluation.normalize_text import normalize
from evaluation.tts.tts_intelligibility import read_resampled


def percentile(values, q):
    return float(np.percentile(values, q)) if values else None


def to_16k(pcm, rate):
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)/32768
    target = np.arange(0, len(audio)/rate, 1/16000)
    return np.interp(target, np.arange(len(audio))/rate, audio).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", default="knowledge/questions.test.jsonl")
    parser.add_argument("--audio-manifest", help="Optional JSONL with question_id, audio_path (16 kHz PCM16) for recorded questions")
    parser.add_argument("--asr-model", default=None)
    parser.add_argument("--output", required=True, help="New directory under reports/raw/")
    args = parser.parse_args()
    import jiwer
    from faster_whisper import WhisperModel
    from dl_voice_agent.speech import PiperTTS
    settings = Settings.environment()
    output = project_path(args.output)
    if not output.is_relative_to(ROOT/"reports/raw"):
        parser.error("Detailed outputs belong under reports/raw/")
    output.mkdir(parents=True, exist_ok=False)
    asr_dir = args.asr_model or default_asr_model()
    asr = WhisperModel(str(project_path(asr_dir)), device=os.getenv("DL_WHISPER_DEVICE", "cpu"),
                       compute_type=os.getenv("DL_WHISPER_COMPUTE_TYPE", "int8"), cpu_threads=4)
    language = None if os.getenv("DL_WHISPER_LANGUAGE", "auto") == "auto" else os.getenv("DL_WHISPER_LANGUAGE")
    tts = PiperTTS(project_path(os.getenv("DL_PIPER_VOICE", "models/ur_PK-aegis_female-medium.onnx")),
                   project_path(os.getenv("DL_PIPER_ENGLISH_VOICE", "models/en_US-lessac-medium.onnx")))
    retriever = Retriever(project_path(settings.corpus), project_path(settings.index))
    provider = TextProvider(settings.provider, settings.model)
    questions = [json.loads(s) for s in project_path(args.questions).read_text(encoding="utf-8").splitlines() if s.strip()]
    recorded = {}
    if args.audio_manifest:
        for line in project_path(args.audio_manifest).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                recorded[row["question_id"]] = row["audio_path"]
    rows = []
    with (output/"turns.jsonl").open("w", encoding="utf-8") as handle:
        for number, question in enumerate(questions):
            if recorded and question["question_id"] not in recorded:
                continue
            if question["question_id"] in recorded:
                audio, source = read_resampled(project_path(recorded[question["question_id"]])), "recorded"
            else:
                audio, source = to_16k(tts._render(question["question"]), tts.sample_rate), "synthetic-piper"
            record = dict(question_id=question["question_id"], language=question["language"], answerable=question["answerable"],
                          input_source=source, audio_seconds=len(audio)/16000, warm=number > 0)
            try:
                t0 = time.perf_counter()
                segments, info = asr.transcribe(audio, language=language, task="transcribe", beam_size=1,
                                                condition_on_previous_text=False, temperature=0.0)
                transcript = " ".join(s.text.strip() for s in segments).strip()
                t1 = time.perf_counter()
                dialogue = Dialogue(provider, retriever, True, settings.threshold, settings.history_turns, settings.top_k)
                answer = dialogue.answer(transcript or "(empty)")
                t2 = time.perf_counter()
                pcm = tts._render(spoken_text(answer["text"]))
                t3 = time.perf_counter()
                reference_hits = [p["chunk_id"] for p in retriever.search(question["question"], k=settings.top_k, threshold=settings.threshold)]
                support = set(question["supporting_chunk_ids"])
                record.update(status="ok", transcript=transcript, detected_language=info.language,
                    asr_wer=jiwer.wer(normalize(question["question"]), normalize(transcript)) if normalize(transcript) else 1.0,
                    asr_s=t1-t0, retrieval_s=answer["retrieval_ms"]/1000, llm_s=answer["generation_ms"]/1000, tts_s=t3-t2,
                    pipeline_s=t3-t0, reply_audio_s=len(pcm)/(2*tts.sample_rate), reply=answer["text"],
                    retrieved_from_asr=[p["chunk_id"] for p in answer["passages"]], retrieved_from_reference=reference_hits,
                    support_retrieved_from_asr=bool(support & {p["chunk_id"] for p in answer["passages"]}) if support else None,
                    support_retrieved_from_reference=bool(support & set(reference_hits)) if support else None)
            except Exception as exc:
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            rows.append(record)
            handle.write(json.dumps(record, ensure_ascii=False)+"\n")
            handle.flush()
            print(f"{len(rows)}/{len(questions)} {record['question_id']} {record['status']}", flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    warm = [r for r in ok if r["warm"]]
    stage = lambda key: dict(p50=percentile([r[key] for r in warm], 50), p95=percentile([r[key] for r in warm], 95))
    answerable = [r for r in ok if r["answerable"]]
    by_language = {}
    for language_group in ("ur", "en", "mixed"):
        group = [r for r in ok if r["language"] == language_group]
        if group:
            by_language[language_group] = dict(questions=len(group), mean_question_wer=statistics.mean(r["asr_wer"] for r in group),
                pipeline_p50_s=percentile([r["pipeline_s"] for r in group if r["warm"]], 50))
    endpoint = float(os.getenv("DL_VAD_MIN_SILENCE_S", "0.55"))
    summary = dict(asr_model=asr_dir, llm=f"{settings.provider}:{settings.model}", input_sources=sorted({r["input_source"] for r in rows}),
        turns=len(rows), failures=len(rows)-len(ok), warm_turns=len(warm),
        stages_warm=dict(asr_s=stage("asr_s"), retrieval_s=stage("retrieval_s"), llm_s=stage("llm_s"), tts_s=stage("tts_s"), pipeline_s=stage("pipeline_s")),
        estimated_endpointing_delay_s=endpoint,
        estimated_speech_end_to_reply_audio_p50_s=(stage("pipeline_s")["p50"] or 0)+endpoint if warm else None,
        mean_spoken_question_wer=statistics.mean(r["asr_wer"] for r in ok) if ok else None, by_language=by_language,
        retrieval_support_from_reference=sum(r["support_retrieved_from_reference"] for r in answerable)/len(answerable) if answerable else None,
        retrieval_support_from_asr=sum(r["support_retrieved_from_asr"] for r in answerable)/len(answerable) if answerable else None,
        timing_boundary="speech-end proxy = end of input audio; ends when the full reply waveform is synthesized (whole-answer TTS). Excludes audio device output.",
        note="Synthetic Piper questions measure the pipeline, not human speech accuracy.")
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
