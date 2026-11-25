"""LiveKit console entry point with per-turn retrieval, local neural speech and turn telemetry.

Run: python -m dl_voice_agent.voice console
Set DL_DEMO_ECHO=true to print transcript, evidence, reply and stage timings for each turn.
"""
import asyncio
import os
from uuid import uuid4

from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli
from livekit.plugins import google, groq, openai, silero

from common.paths import ROOT, project_path
from .config import Settings, default_asr_model
from .dialogue import SYSTEM, evidence_message, language_note, retrieval_query, spoken_text
from .retrieval import Retriever
from .speech import ElevenLabsTTS, PiperTTS, WhisperSTT
from .telemetry import EventLog


def _chunk_text(chunk):
    if isinstance(chunk, str):
        return chunk
    delta = getattr(chunk, "delta", None)
    return (getattr(delta, "content", None) or "") if delta is not None else ""


class EducationAgent(Agent):
    def __init__(self, retriever, settings, events):
        super().__init__(instructions=SYSTEM)
        self.retriever, self.settings, self.events = retriever, settings, events

    async def on_enter(self):
        self.session.say("السلام علیکم! آپ کس یونیورسٹی یا پروگرام کے بارے میں جاننا چاہتے ہیں؟", allow_interruptions=True)

    async def llm_node(self, chat_ctx, tools, model_settings):
        recent = [dict(role=m.role, content=m.text_content) for m in chat_ctx.items
                  if getattr(m, "role", None) in {"user", "assistant"} and getattr(m, "text_content", None)]
        question = next((m["content"] for m in reversed(recent) if m["role"] == "user"), "")
        if not question:
            return
        query = retrieval_query(question, recent[:-1])
        self.events.write("retrieval_start", rag=self.settings.rag)
        passages = await asyncio.to_thread(self.retriever.search, query, self.settings.top_k, self.settings.threshold) if self.retriever else []
        self.events.write("retrieval_complete", chunk_ids=[p["chunk_id"] for p in passages],
                          sources=sorted({p["source_url"] for p in passages}),
                          scores=[round(p["score"], 3) for p in passages], rag=self.settings.rag)
        # Create fresh bounded context every turn: old evidence never persists into later turns.
        from livekit.agents.llm import ChatContext
        bounded = ChatContext()
        bounded.add_message(role="system", content=SYSTEM)
        for message in recent[:-1][-2*self.settings.history_turns:]:
            bounded.add_message(role=message["role"], content=message["content"])
        bounded.add_message(role="system", content=language_note(question))
        bounded.add_message(role="system", content=evidence_message(passages, self.settings.rag))
        bounded.add_message(role="user", content=question)
        first, parts = True, []
        self.events.write("llm_start")
        try:
            async for chunk in Agent.default.llm_node(self, bounded, [], model_settings):
                if first:
                    self.events.write("first_llm_chunk")
                    first = False
                parts.append(_chunk_text(chunk))
                yield chunk
        except asyncio.CancelledError:
            self.events.write("generation_cancelled")
            raise
        self.events.write("llm_complete", reply="".join(parts))

    async def tts_node(self, text, model_settings):
        async def speech_text():
            parts = []
            async for part in text:
                parts.append(part)
            # Buffer before stripping: IDs and URLs may span model chunks.
            clean = spoken_text("".join(parts))
            self.events.write("tts_text_ready", characters=len(clean))
            if clean:
                yield clean
        first = True
        async for frame in Agent.default.tts_node(self, speech_text(), model_settings):
            if first:
                self.events.write("first_tts_frame", timing_boundary="generated PCM, not audible playback")
                first = False
            yield frame


def build_llm(settings):
    if not settings.model:
        raise ValueError("Set DL_LLM_MODEL explicitly in .env")
    if settings.provider == "ollama":
        base = os.getenv("DL_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        return openai.LLM.with_ollama(model=settings.model, base_url=base+"/v1", temperature=0)
    if settings.provider == "gemini":
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("Set GEMINI_API_KEY in .env")
        return google.LLM(model=settings.model, api_key=key, temperature=0, max_output_tokens=512)
    if settings.provider == "groq":
        key = os.getenv("GROQ_API_KEY")
        if not key:
            raise ValueError("Set GROQ_API_KEY in .env")
        return groq.LLM(model=settings.model, api_key=key, temperature=0, max_completion_tokens=512)
    raise ValueError("DL_LLM_PROVIDER must be ollama, gemini or groq")


def vad_options():
    """Silero endpointing parameters, configurable for the VAD module."""
    return dict(min_speech_duration=float(os.getenv("DL_VAD_MIN_SPEECH_S", "0.05")),
                min_silence_duration=float(os.getenv("DL_VAD_MIN_SILENCE_S", "0.55")),
                prefix_padding_duration=float(os.getenv("DL_VAD_PREFIX_PADDING_S", "0.5")),
                max_buffered_speech=float(os.getenv("DL_VAD_MAX_SPEECH_S", "30")),
                activation_threshold=float(os.getenv("DL_VAD_ACTIVATION", "0.5")))


server = AgentServer()


@server.rtc_session(agent_name="dl-education")
async def entrypoint(ctx: JobContext):
    settings = Settings.environment()
    llm = build_llm(settings)
    echo = os.getenv("DL_DEMO_ECHO", "false").lower() == "true"
    events = EventLog(ROOT/"data/sessions"/f"{uuid4().hex}.jsonl", echo=echo)
    retriever = await asyncio.to_thread(Retriever, project_path(settings.corpus), project_path(settings.index)) if settings.rag else None
    asr_model = os.getenv("DL_WHISPER_MODEL") or default_asr_model()
    options = vad_options()
    tts_provider = os.getenv("DL_TTS_PROVIDER", "piper").strip().lower()

    def on_asr(text, language, decode_ms, started_wall, ended_wall):
        events.write("asr_complete", text=text, language=language, decode_ms=round(decode_ms, 1),
                     asr_start_wall_s=started_wall, wall_s=ended_wall)

    def speech_models():
        stt = WhisperSTT(model=str(project_path(asr_model)),
            device=os.getenv("DL_WHISPER_DEVICE", "cpu"), compute_type=os.getenv("DL_WHISPER_COMPUTE_TYPE", "int8"),
            language=None if os.getenv("DL_WHISPER_LANGUAGE", "auto") == "auto" else os.getenv("DL_WHISPER_LANGUAGE"),
            on_result=on_asr)
        if tts_provider == "elevenlabs":
            tts = ElevenLabsTTS(api_key=os.getenv("ELEVEN_API_KEY", ""), voice_id=os.getenv("DL_ELEVENLABS_VOICE_ID", ""),
                model=os.getenv("DL_ELEVENLABS_MODEL", "eleven_v3"),
                sample_rate=int(os.getenv("DL_ELEVENLABS_SAMPLE_RATE", "22050")))
        elif tts_provider == "piper":
            tts = PiperTTS(project_path(os.getenv("DL_PIPER_VOICE", "models/ur_PK-aegis_female-medium.onnx")),
                project_path(os.getenv("DL_PIPER_ENGLISH_VOICE", "models/en_US-lessac-medium.onnx")))
        else:
            raise ValueError("DL_TTS_PROVIDER must be piper or elevenlabs")
        return stt, tts
    stt, tts = await asyncio.to_thread(speech_models)
    tts_name = f"elevenlabs:{os.getenv('DL_ELEVENLABS_MODEL', 'eleven_v3')}" if tts_provider == "elevenlabs" else "piper"
    events.write("session_start", asr_model=asr_model, llm=f"{settings.provider}:{settings.model}", tts=tts_name, rag=settings.rag,
                 vad=options, top_k=settings.top_k, threshold=settings.threshold)
    session = AgentSession(stt=stt, llm=llm, tts=tts, vad=silero.VAD.load(**options),
        turn_handling={"turn_detection": "vad", "interruption": {"mode": "vad", "min_duration": 0.25}})
    state = {"agent": "initializing"}

    @session.on("user_state_changed")
    def user_state(event):
        if event.new_state == "speaking":
            if state["agent"] == "speaking":
                events.write("barge_in", wall_s=event.created_at)
            events.next_turn()
            events.write("speech_start", wall_s=event.created_at)
        elif event.old_state == "speaking" and event.new_state == "listening":
            # VAD end of speech: Silero has already waited min_silence_duration.
            events.write("speech_end_vad", wall_s=event.created_at,
                         estimated_acoustic_end_wall_s=event.created_at-options["min_silence_duration"])

    @session.on("agent_state_changed")
    def agent_state(event):
        state["agent"] = event.new_state
        kind = "playback_start" if event.new_state == "speaking" else "agent_state"
        events.write(kind, old=event.old_state, new=event.new_state, wall_s=event.created_at,
                     timing_boundary="audio handed to the output device" if kind == "playback_start" else None)

    @session.on("user_input_transcribed")
    def transcript(event):
        if event.is_final:
            events.write("final_transcript", text=event.transcript)

    @session.on("metrics_collected")
    def metrics(event):
        values = event.metrics.model_dump() if hasattr(event.metrics, "model_dump") else str(event.metrics)
        events.write("framework_metrics", metrics=values)

    await session.start(room=ctx.room, agent=EducationAgent(retriever, settings, events), record=False)


if __name__ == "__main__":
    cli.run_app(server)
