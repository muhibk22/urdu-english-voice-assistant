"""Score personal cards, or the frozen A3 development set, using the lab decoder."""
import argparse
import json
from importlib.metadata import version
from collections import Counter
import re

from faster_whisper import decode_audio
from common.paths import ROOT, digest, project_path
from dl_voice_agent.lab import lane_models, load_cards, load_whisper, score, transcribe
from dl_voice_agent.speech import guard_segments
from evaluation.normalize_text import VERSION, normalize
from training.progress import save_json

NAMES = ("A0", "A1-003", "A2-001")
GROUPS = ("ur", "en", "mixed")


def personal():
    cards = [c for c in load_cards() if c.get("source") != "fleurs-test"]
    if len(cards) != 12:
        raise ValueError("Expected 12 local prompts")
    return [dict(audio_path=f"card recordings/{n}.ogg", language_group=c["category"],
                 transcript=c["text"], utterance_id=c["id"]) for n, c in enumerate(cards, 1)]


def mixed_diagnostic(rows, samples):
    """Strict word multiset overlap within each mixed card, with no transliteration."""
    hits = tokens = both = clips = 0
    for row, sample in zip(rows, samples, strict=True):
        if row["id"] != sample["utterance_id"]:
            raise ValueError("Unpaired transcripts")
        if row["group"] != "mixed":
            continue
        ref = Counter(w for w in normalize(sample["transcript"]).split() if re.search("[a-z]", w))
        text = normalize(row["clean_text"])
        tokens += sum(ref.values())
        hits += sum((ref & Counter(text.split())).values())
        both += int(bool(re.search("[a-z]", text)) and any("\u0600" <= c <= "\u06ff" and c.isalpha() for c in text))
        clips += 1
    return dict(clips=clips, both_scripts=both, latin_tokens=tokens, matched_latin_tokens=hits)


def summary(rows, field):
    out = {}
    for cat in (*GROUPS, "all"):
        group = [r[field] for r in rows if cat == "all" or r["group"] == cat]
        counts = {k: sum(v[k] for v in group) for k in
                  ("errors", "ref_words", "char_edits", "ref_chars", "substitutions", "insertions", "deletions")}
        out[cat] = dict(counts, n=len(group), wer=counts["errors"]/counts["ref_words"],
                        cer=counts["char_edits"]/counts["ref_chars"])
    out["macro_wer"] = sum(out[g]["wer"] for g in GROUPS)/3
    return out


def table(data):
    lines = ["| Model | Urdu WER | English WER | Mixed WER | Edits / words | WER | CER | Macro WER |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, item in data.items():
        a = item["all"]
        parts = [name] + [f"{item[g]['wer']:.2%}" for g in GROUPS] + [
            f"{a['errors']} / {a['ref_words']}", f"{a['wer']:.2%}", f"{a['cer']:.2%}", f"{item['macro_wer']:.2%}"]
        lines.append("| " + " | ".join(parts) + " |")
    return "\n".join(lines)


def run(name, path, samples, output):
    import ctranslate2
    info = dict(model=name, model_sha256=digest(path/"model.bin"), path=path.relative_to(ROOT).as_posix(),
                language="auto", beam=1, temperature=0, previous_text=False, vad=False,
                normalization=VERSION, device="cuda", compute="float16",
                packages={p: version(p) for p in ("faster-whisper", "ctranslate2", "jiwer")},
                inputs=[(r["utterance_id"],digest(project_path(r["audio_path"]))) for r in samples])
    if not ctranslate2.get_cuda_device_count():
        raise RuntimeError("CUDA required")
    model, compute = load_whisper(path, "cuda")
    if compute != "float16" or model.model.compute_type != compute:
        raise RuntimeError("All lanes require float16 for this protocol")
    rows = []
    for n,r in enumerate(samples, 1):
        audio = decode_audio(str(project_path(r["audio_path"])), sampling_rate=16000)
        segments, detected = transcribe(model, audio)
        segs = list(segments)
        raw = " ".join(s.text.strip() for s in segs if not (s.no_speech_prob > .6 and s.avg_logprob < -1.)).strip()
        clean, reasons = guard_segments(segs, len(audio)/16000)
        item = dict(id=r["utterance_id"], group=r["language_group"], language=detected.language,
                    changes=reasons, raw_text=raw, clean_text=clean)
        for variant in ("raw","clean"):
            result = score(r["transcript"],item[variant+"_text"])
            result.pop("alignment")
            item[variant] = result
        rows.append(item)
        if n%20 == 0 or n == len(samples):
            print(name,n,"/",len(samples),flush=True)
    info["mixed_diagnostic"] = mixed_diagnostic(rows, samples)
    save_json(output/(name+".json"),dict(info=info,rows=rows))
    return {k:summary(rows,k) for k in ("clean","raw")},info


def compare(out, samples, a3=None):
    out.mkdir(exist_ok=True,parents=True)
    paths = lane_models()
    models = dict(zip(NAMES, [paths[k] for k in ("pretrained","finetuned","augmented")]))
    if a3:
        models["A3"] = project_path(f"models/asr-deploy/{a3}-ct2-fp16")
    result = dict(clean={},raw={},models={})
    inputs = None
    for name,path in models.items():
        metrics, info = run(name, path, samples, out)
        current = info.pop("inputs")
        if inputs is not None and inputs != current:
            raise RuntimeError("Audio changed across lanes")
        inputs = current
        result["models"][name] = info
        for k,v in metrics.items():
            result[k][name] = v
    save_json(out/"summary.json",result)
    print(table(result["clean"]))
    print(table(result["raw"]))
    return result


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="reports/raw/asr/cards-auto-001")
    args = parser.parse_args()
    out = project_path(args.output)
    if not out.is_relative_to(ROOT/"reports/raw/asr") or out.exists():
        parser.error("Choose a fresh directory under reports/raw/asr")
    compare(out, personal())

