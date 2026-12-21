"""Check the exported A5 CTranslate2 model against the training run's own dev predictions.

Decodes the first N dev clips with faster-whisper (greedy, automatic language, as in training) and
prints aggregate numbers only: agreement with the run's cached predictions and WER of both against
the references. No transcripts are printed.

    .venv\\Scripts\\python.exe scripts\\lab\\check_a5_medium.py [N]
"""
import json, sys, time
from pathlib import Path

import jiwer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.normalize_text import normalize  # identical file to the training bundle's normaliser

AWAAZ = Path(r"C:\AwaazLocal")
RUN = AWAAZ/"runs/awaaz-night/laptop/A5"
CT2 = ROOT/"models/asr-deploy/A5-medium-ct2-fp16"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 96
    step = json.loads((RUN/"best.json").read_text("utf8"))["step"]
    rows = [r for r in json.loads((AWAAZ/"data/local/overnight-v1/manifest.json").read_text("utf8")) if r["split"] == "dev"]
    cache = RUN/f"pred-{step:05d}"
    preds = []
    for start in range(0, n, 16):
        preds += json.loads((cache/f"{start}.json").read_text("utf8"))
    rows, preds = rows[:n], preds[:n]
    from dl_voice_agent.speech import _add_windows_cuda_bins
    _add_windows_cuda_bins()  # cuBLAS/cuDNN DLLs, as the app loads them
    from faster_whisper import WhisperModel
    model = WhisperModel(str(CT2), device="cuda", compute_type="float16")
    out, started = [], time.perf_counter()
    for r in rows:
        segs, _ = model.transcribe(str(AWAAZ/r["audio_path"]), task="transcribe", beam_size=1, temperature=0.0,
                                   condition_on_previous_text=False, without_timestamps=True)
        out.append(" ".join(s.text.strip() for s in segs))
    secs = time.perf_counter() - started
    ref = [normalize(r["transcript"]) for r in rows]
    a = [normalize(t) for t in preds]
    b = [normalize(t) for t in out]
    same = sum(x == y for x, y in zip(a, b))
    keep = [i for i, x in enumerate(ref) if x]
    w = lambda hyp: jiwer.wer([ref[i] for i in keep], [hyp[i] or "-" for i in keep])
    print(json.dumps(dict(step=step, clips=n, identical_after_normalisation=same,
                          training_wer=round(100*w(a), 2), export_wer=round(100*w(b), 2),
                          seconds_per_clip=round(secs/n, 3)), indent=1))


if __name__ == "__main__":
    main()
