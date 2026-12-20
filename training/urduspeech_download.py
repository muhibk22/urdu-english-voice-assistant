"""Pinned UrduSpeech pilot. Only corpus files enter the project cache."""
import concurrent.futures as cf
import hashlib
import json
import random
import re
import threading
import time
from pathlib import Path, PurePosixPath

import requests

REV = "16dd380cfd9049a3db7f06a98e878086916bf833"
BASE = "https://huggingface.co/"
REPO = "datasets/ASLP-lab/UrduSpeech"
CACHE = Path(__file__).resolve().parents[1] / "data/public/urduspeech" / REV
local = threading.local()


def fetch(url, params=None):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(10):
        try:
            resp = local.session.get(url, params=params, timeout=(15, 80))
            if resp.status_code == 429:
                wait = re.search(r"t=(\d+)", resp.headers.get("ratelimit", ""))
                time.sleep(int(wait[1]) + 3 if wait else 65)
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as ex:
            if attempt == 9 or getattr(ex.response, 'status_code', 0) == 404:
                raise
            time.sleep(min(45, 2**attempt))
    raise RuntimeError("Rate limited. Run again to resume.")


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def index():
    path = CACHE / "index.json"
    if path.exists():
        return read(path)
    records = []
    url = BASE+"api/"+REPO+"/tree/"+REV+"/corpus?recursive=true&limit=1000"
    while url:
        response = fetch(url)
        for item in response.json():
            p = item["path"]
            if p.endswith((".wav", "_final_transcription.jsonl")):
                records.append([p, item["size"], item.get("lfs", {}).get("oid", item["oid"])])
        url = response.links.get("next", {}).get("url")
        if len(records)//1000 % 10 == 0:
            print("Indexed", len(records))
    if len(records) < 60000:
        raise ValueError(len(records))
    save(path, json.dumps(records).encode())
    return records


def check(data, size, digest):
    if len(data) != size:
        return False
    if len(digest) == 40:
        return hashlib.sha1(b"blob "+str(size).encode()+b"\0"+data).hexdigest() == digest
    return hashlib.sha256(data).hexdigest() == digest


def obtain(rec):
    p, size, digest = rec
    dest = (CACHE / p).resolve()
    if not dest.is_relative_to(CACHE.resolve()):
        raise ValueError(p)
    if dest.exists() and check(dest.read_bytes(), size, digest):
        return dest
    data = fetch(BASE+REPO+"/resolve/"+REV+"/"+p).content
    if not check(data, size, digest):
        raise ValueError("Checksum failed "+p)
    save(dest, data)
    return dest


def metadata():
    recs = index()
    metas = [i for i in recs if i[0].endswith(".jsonl")]
    with cf.ThreadPoolExecutor(8) as pool:
        for _ in pool.map(obtain, metas):
            pass
    print("Transcripts", len(metas))
    return recs


def select():
    records = metadata()
    files = {r[0]: r for r in records}
    choices = []
    rng = random.Random(42)
    for name, _, _ in records:
        if not name.endswith(".jsonl"):
            continue
        folder = PurePosixPath(name).parent
        subset = folder.parts[1]
        lang = {"US-CS":"mixed", "US-EngPk":"en", "US-Std":"ur"}[subset]
        for line in (CACHE/name).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            key = str(folder/"audio"/item["Audio_Clip"])
            if key not in files or not item.get("Speaker_id"):
                continue
            text = item["Transcription"].strip()
            try:
                dur, conf = float(item["Duration_seconds"]), float(item["Confidence_score"])
            except (TypeError, ValueError):
                continue
            if not 2 <= dur <= 25 or not .9 <= conf <= 1 or len(text.split()) < 3:
                continue
            en = bool(re.search("[A-Za-z]", text))
            ur = any('\u0600' <= c <= '\u06ff' and c.isalpha() for c in text)
            if (en,ur) != (lang != "ur",lang != "en"):
                continue
            talk = folder.name in ("vlogs","interview","roadside_interview","podcast","youtube_review")
            row = dict(file=files[key], transcript=text, speaker_id=item["Speaker_id"],
                       language_group=lang, duration=dur, confidence=conf)
            choices.append((not talk, dur>14, rng.random(), row))
    budget = {"mixed": 7_500_000_000, "ur": 3_500_000_000, "en": 4_000_000_000}
    seen, selected = set(), []
    for _,_,_,row in sorted(choices):
        _,size,sha = row["file"]
        lang = row["language_group"]
        if sha in seen or size > budget[lang]:
            continue
        selected.append(row)
        budget[lang] -= size
        seen.add(sha)
    for _,_,_,row in sorted(choices):
        _,size,sha = row["file"]
        if sha not in seen and size <= sum(budget.values()) and row["language_group"]=="mixed":
            selected.append(row)
            budget["mixed"] -= size
            seen.add(sha)
    rng.shuffle(selected)
    for lang in budget:
        subset = [r for r in selected if r["language_group"] == lang]
        print(lang, len(subset), sum(i["file"][1] for i in subset), round(sum(i["duration"] for i in subset)/3600,2),"hours")
    if sum(budget.values()) > 1_000_000:
        raise ValueError("Insufficient eligible audio")
    save(CACHE/"selection.json",json.dumps(selected,ensure_ascii=False).encode())
    return selected


def download():
    from common.paths import digest
    from training.prepare_urduspeech import SOURCE_HASH
    manifest = CACHE/"selection.json"
    rows = read(manifest) if manifest.is_file() and digest(manifest)==SOURCE_HASH else select()
    if digest(CACHE/"selection.json") != SOURCE_HASH:
        raise ValueError("Unexpected selection checksum")
    with cf.ThreadPoolExecutor(12) as pool:
        jobs = [pool.submit(obtain, r["file"]) for r in rows]
        for n, job in enumerate(cf.as_completed(jobs),1):
            job.result()
            if n%200 == 0 or n == len(rows):
                print(f"Verified {n}/{len(rows)}", flush=True)
    save(CACHE/"verified.json", json.dumps(dict(revision=REV, clips=len(rows),
         bytes=sum(r["file"][1] for r in rows), selection_sha256=SOURCE_HASH),indent=2).encode())
    print("All source checksums verified")


if __name__ == "__main__":
    download()

