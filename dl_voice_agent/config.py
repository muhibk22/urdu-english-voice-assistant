from dataclasses import dataclass
import json
import os

from common.paths import ROOT, project_path

PRETRAINED_ASR = "models/asr-small/536b0662742c02347bc0e980a01041f333bce120"
DEPLOYED_ASR_RECORD = "models/asr-deploy/DEPLOYED.json"


def default_asr_model():
    """The exported fine-tuned model selected by the frozen rule, else the pretrained baseline."""
    record = ROOT/DEPLOYED_ASR_RECORD
    if record.is_file():
        deployed = json.loads(record.read_text(encoding="utf-8"))
        if (project_path(deployed["ct2_directory"])/"model.bin").is_file():
            return deployed["ct2_directory"]
    return PRETRAINED_ASR


@dataclass(frozen=True)
class Settings:
    corpus: str = "knowledge/passages.jsonl"
    index: str = "knowledge/index/e5-v1"
    provider: str = "ollama"
    model: str = ""
    rag: bool = True
    top_k: int = 3
    threshold: float = 0.75
    history_turns: int = 6
    ollama_url: str = "http://127.0.0.1:11434"

    @classmethod
    def environment(cls):
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
        return cls(corpus=os.getenv("DL_CORPUS", cls.corpus), index=os.getenv("DL_INDEX", cls.index),
                   provider=os.getenv("DL_LLM_PROVIDER", cls.provider), model=os.getenv("DL_LLM_MODEL", ""),
                   rag=os.getenv("DL_RAG", "true").lower() == "true",
                   top_k=int(os.getenv("DL_RETRIEVAL_TOP_K", "3")),
                   threshold=float(os.getenv("DL_RETRIEVAL_THRESHOLD", "0.75")),
                   history_turns=int(os.getenv("DL_HISTORY_TURNS", "6")))


def vad_options():
    """Silero endpointing parameters, shared by the voice console and the web call."""
    return dict(min_speech_duration=float(os.getenv("DL_VAD_MIN_SPEECH_S", "0.05")),
                min_silence_duration=float(os.getenv("DL_VAD_MIN_SILENCE_S", "0.55")),
                prefix_padding_duration=float(os.getenv("DL_VAD_PREFIX_PADDING_S", "0.5")),
                max_buffered_speech=float(os.getenv("DL_VAD_MAX_SPEECH_S", "30")),
                activation_threshold=float(os.getenv("DL_VAD_ACTIVATION", "0.5")))
