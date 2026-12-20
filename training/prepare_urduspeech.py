"""Build A3 train and dev only. Never read benchmark audio or FLEURS test clips."""
from collections import Counter
import hashlib
import json
import random
import re

from common.paths import ROOT, digest, project_path
from evaluation.normalize_text import normalize
from training.urduspeech_download import CACHE, REV, read, save

SOURCE_HASH = "5abdc55458984f7fe8e98debcdc4aa6b5088be1d2d58b493f644f88b21d1eb6e"
BASE = ROOT / "data/urduspeech-a3-001"
GROUPS = ("ur", "en", "mixed")
LIMITS = {"ur": 3*3600, "en": 3.25*3600, "mixed": 7.25*3600, "replay": 5400}


def split_for(speaker):
    key = hashlib.sha256(("42/"+speaker).encode()).hexdigest()
    return "dev" if int(key,16) % 100 < 12 else "train"


def prefix(text, group):
    if group != "mixed":
        return group
    # The language token supervises the dominant script. Leave actual mixed text intact.
    tokens = text.split()
    latin = sum(bool(re.search("[a-zA-Z]", w)) for w in tokens)
    urdu = sum(any("\u0600" <= c <= "\u06ff" and c.isalpha() for c in w) for w in tokens)
    return "en" if latin > urdu else "ur"


def validate(path):
    import wave
    rows = [json.loads(s) for s in path.read_bytes().splitlines()]
    seen, speakers, groups = set(), {}, set()
    for r in rows:
        g, split = r["language_group"], r["split"]
        if g not in GROUPS or split not in ("train","dev") or r["condition"] != "original":
            raise ValueError("Invalid group, split or condition")
        source = r["source_dataset"]
        audio = project_path(r["audio_path"])
        if source == "ASLP-lab/UrduSpeech":
            sp = r["speaker_id"]
            if not sp or speakers.setdefault(sp, split) != split or split_for(sp) != split:
                raise ValueError("Speaker leakage")
            if not audio.is_relative_to(BASE) or r["source_revision"] != REV:
                raise ValueError("Unknown source")
        elif not (source == "google/fleurs" and g == "en" and split == "train" and
                  audio.is_relative_to(ROOT/"data/public/fleurs/pcm16-v1/audio/en_us/train")):
            raise ValueError("Only FLEURS English train can be replayed")
        if prefix(r["transcript"],g) != r["label_language"] or not normalize(r["transcript"]):
            raise ValueError("Invalid transcript policy")
        for field in ("audio_sha256","utterance_id","transcript"):
            key = field, normalize(r[field]) if field == "transcript" else r[field]
            if key in seen:
                raise ValueError("Duplicate " + field)
            seen.add(key)
        if digest(audio) != r["audio_sha256"]:
            raise ValueError("Audio checksum mismatch")
        with wave.open(str(audio)) as f:
            if (f.getframerate(),f.getsampwidth(),f.getnchannels()) != (16000,2,1) or not 0 < f.getnframes() <= 480000:
                raise ValueError("Invalid WAV")
        groups.add((split,g))
    if len(groups) != 6:
        raise ValueError("Need all three groups in both splits")
    return rows


def convert(src, target):
    import math
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    a, rate = sf.read(src, dtype="float32", always_2d=True)
    if not 2 <= len(a)/rate <= 30 or not np.isfinite(a).all():
        return None
    common = math.gcd(rate,16000)
    x = resample_poly(a.mean(axis=1),16000//common,rate//common)
    if len(x) > 480000 or np.max(abs(x)) < .001:
        return None
    dest = target.with_suffix(".part")
    sf.write(dest, np.clip(x, -1, 32767/32768), 16000, format="WAV",subtype="PCM_16")
    dest.replace(target)
    return len(x)/16000


def prepare(smoke=False):
    from transformers import WhisperTokenizerFast
    source = CACHE/"selection.json"
    if digest(source) != SOURCE_HASH:
        raise ValueError("Unrecognized source selection")
    freeze = read(ROOT/"reports/asr/FINAL_FREEZE.json")
    tokenizer = WhisperTokenizerFast.from_pretrained(str(project_path(freeze["models"]["A0"]["directory"])),
                                                   local_files_only=True)
    folder = BASE/("smoke" if smoke else "pilot")
    (folder/"pcm").mkdir(exist_ok=True,parents=True)
    path = folder/"manifest.jsonl"
    if path.exists() and (folder/"stats.json").exists():
        if digest(path) != read(folder/"stats.json")["manifest_sha256"]:
            raise ValueError("Prepared manifest changed")
        validate(path)
        return path
    counters, seconds, rejected = Counter(), Counter(), Counter()
    output, hashes, refs = [], set(), set()
    def accept(row, bucket):
        text = normalize(row["transcript"])
        if text in refs or not text or row["audio_sha256"] in hashes:
            rejected["duplicates_or_empty"] += 1
            return
        if len(tokenizer(row["transcript"]).input_ids) > 440:
            rejected["label_length"] += 1
            return
        refs.add(text)
        hashes.add(row["audio_sha256"])
        output.append(row)
        counters[bucket] += 1
        seconds[bucket] += row["duration_s"]
        if len(output)%500 == 0:
            print("Prepared",len(output),flush=True)
    for item in read(source):
        group = item["language_group"]
        split = split_for(item["speaker_id"])
        bucket = group if split=="train" else "dev_"+group
        if smoke and counters[bucket] >= (1 if split=="dev" else 5):
            continue
        if split == "dev" and counters[bucket] >= 120:
            continue
        if split == "train" and seconds[bucket] >= LIMITS[group]:
            continue
        rel,size,sha = item["file"]
        src = CACHE/rel
        if smoke and not src.exists():
            continue
        if not rel.startswith("corpus/") or src.stat().st_size != size or digest(src) != sha:
            raise ValueError("Invalid source "+rel)
        target = folder/"pcm"/(sha+".wav")
        duration = convert(src,target)
        if not duration or abs(duration-item["duration"]) > max(1.5,item["duration"]*.25):
            rejected["duration_or_silence"] += 1
            continue
        accept(dict(utterance_id="us-"+sha, audio_path=target.relative_to(ROOT).as_posix(),
                    audio_sha256=digest(target), duration_s=duration, speaker_id=item["speaker_id"],
                    source_dataset="ASLP-lab/UrduSpeech",source_revision=REV,source_path=rel,
                    source_sha256=sha,confidence=item["confidence"],condition="original",split=split,
                    split_policy="speaker_hash_v1",language_group=group,
                    transcript=item["transcript"],label_language=prefix(item["transcript"],group)),bucket)
    fleurs = freeze["test_manifests"]["clean"]
    manifest = project_path(fleurs["path"])
    if digest(manifest) != fleurs["sha256"]:
        raise ValueError("FLEURS manifest changed")
    en = [r for r in map(json.loads,manifest.read_bytes().splitlines())
          if r["split"]=="train" and r["language_group"]=="en"]
    random.Random(42).shuffle(en)
    for r in en:
        n_train = sum(counters[k] for k in LIMITS)
        if (seconds["replay"] >= LIMITS["replay"] and n_train % 16 == 0) or (smoke and counters["replay"]):
            break
        accept(r,"replay")
    if not smoke and (any(counters["dev_"+g] != 120 for g in GROUPS)
                      or any(seconds[k] < .85*v for k,v in LIMITS.items())):
        raise ValueError(f"Insufficient eligible data {counters} {seconds}")
    payload = "".join(json.dumps(r,ensure_ascii=False)+"\n" for r in output).encode()
    save(path,payload)
    validate(path)
    stats = dict(manifest_sha256=digest(path), source_sha256=SOURCE_HASH, revision=REV,
                 counts=counters, seconds=seconds, rejected=rejected,
                 speaker_groups={s:len({r["speaker_id"] for r in output if r["split"]==s and r.get("speaker_id")})
                                 for s in ("train","dev")})
    save(folder/"stats.json",json.dumps(stats,indent=2).encode())
    print(stats)
    return path


if __name__ == "__main__":
    prepare()

