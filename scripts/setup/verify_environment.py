"""Record the local application environment: package versions, devices and model loading."""
from datetime import date
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    import ctranslate2
    from livekit.plugins import silero
    from piper import PiperVoice
    import sounddevice
    silero.VAD.load()
    voice = PiperVoice.load(ROOT / "models/ur_PK-aegis_female-medium.onnx")
    check = subprocess.run([sys.executable, "-m", "pip", "check"], capture_output=True, text=True)
    report = {
        "date": date.today().isoformat(), "python": platform.python_version(),
        "executable": Path(sys.executable).resolve().relative_to(ROOT).as_posix() if Path(sys.executable).resolve().is_relative_to(ROOT) else Path(sys.executable).name,
        "platform": platform.platform(),
        "packages": {p: version(p) for p in ("faster-whisper", "ctranslate2", "jiwer", "livekit-agents", "piper-tts", "sounddevice")},
        "dependency_check": check.stdout.strip(), "dependency_check_passed": check.returncode == 0,
        "cpu_compute_types": sorted(ctranslate2.get_supported_compute_types("cpu")),
        "cuda_device_count": ctranslate2.get_cuda_device_count(), "cuda_inference_verified": False,
        "silero_load_passed": True, "piper_load_passed": True,
        "piper_sample_rate": voice.config.sample_rate,
        "audio_device_count": len(sounddevice.query_devices()),
        "microphone_recorded": False,
        "training_environment_ready": (ROOT/".venv-train/Scripts/python.exe").exists() and (ROOT/"reports/checks/TRAINING_SMOKE_RESULT.json").exists(),
        "english_piper_available": (ROOT/"models/en_US-lessac-medium.onnx").exists(),
        "neural_retrieval_index_available": (ROOT/"knowledge/index/e5-v1/metadata.json").exists(),
        "notes": "Device listing only; no recording."
    }
    destination = ROOT / "reports/checks/ENVIRONMENT_VERIFICATION.json"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(destination)
    if check.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
