from dataclasses import dataclass
import json
import os

from common.paths import ROOT, project_path

PRETRAINED_ASR = "models/asr-small/536b0662742c02347bc0e980a01041f333bce120"
DEPLOYED_ASR_RECORD = "models/asr-deploy/DEPLOYED.json"


KNOWN_ASR_TITLES = {"A1-run003-ct2-fp16": "A1 Small (FLEURS)", "A2-run001-ct2-fp16": "A2 Small (FLEURS + augment)"}


def asr_catalog():
    """Every exported speech model in models/asr-deploy (a folder with model.bin), deployed A1 first.

    Each entry: id (folder name), title, path (project-relative) and note. A folder's EXPORT.json may set
    "title" and "note" (models exported from the overnight runs do)."""
    root = project_path("models/asr-deploy")
    entries = []
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if (p/"model.bin").is_file()):
            meta = {}
            if (folder/"EXPORT.json").is_file():
                try:
                    meta = json.loads((folder/"EXPORT.json").read_text(encoding="utf-8"))
                except ValueError:
                    meta = {}
            entries.append(dict(id=folder.name, title=meta.get("title") or KNOWN_ASR_TITLES.get(folder.name, folder.name),
                                path=f"models/asr-deploy/{folder.name}", note=meta.get("note", "")))
    deployed = default_asr_model()
    entries.sort(key=lambda e: (e["path"] != deployed, e["id"]))
    return entries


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
