"""Fetch official training artifacts in verified, resumable HTTP ranges."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
ASSETS = [
    dict(name="whisper-small", url="https://huggingface.co/openai/whisper-small/resolve/973afd24965f72e36ca33b3055d56a652f456b4d/model.safetensors",
         size=966995080, sha256="1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b",
         output="models/training/openai--whisper-small/973afd24965f72e36ca33b3055d56a652f456b4d/model.safetensors"),
    dict(name="torch-cu128", url="https://download-r2.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp311-cp311-win_amd64.whl",
         size=3461420395, sha256="34c55443aafd31046a7963b63d30bc3b628ee4a704f826796c865fdfd05bb596",
         output="artifacts/downloads/torch-2.8.0+cu128-cp311-cp311-win_amd64.whl"),
]


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(asset):
    target = ROOT/asset["output"]
    if target.exists():
        if sha(target) != asset["sha256"]:
            raise ValueError("Existing artifact checksum mismatch")
        return
    parts = ROOT/"artifacts/downloads"/(asset["name"]+"-parts")
    parts.mkdir(parents=True, exist_ok=True)
    chunk = 16*1024*1024
    ranges = [(start, min(start+chunk, asset["size"])-1) for start in range(0, asset["size"], chunk)]
    def part(bounds):
        start, end = bounds
        path = parts/f"{start:012d}.part"
        marker = parts/f"{start:012d}.json"
        if path.exists() and marker.exists():
            meta = json.loads(marker.read_text())
            if path.stat().st_size == end-start+1 and sha(path) == meta["sha256"]:
                return path.stat().st_size
        for attempt in range(4):
            try:
                url = asset["url"]+f"?download=true&range_start={start}"
                response = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=(20,60))
                response.raise_for_status()
                expected = f"bytes {start}-{end}/{asset['size']}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected or len(response.content) != end-start+1:
                    raise ValueError("Incorrect HTTP range response")
                path.write_bytes(response.content)
                marker.write_text(json.dumps(dict(sha256=sha(path), bytes=len(response.content))), encoding="utf-8")
                return len(response.content)
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2)
    done = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for future in as_completed([pool.submit(part, bounds) for bounds in ranges]):
            done += future.result()
            print(f"{asset['name']}: {done/1e9:.2f}/{asset['size']/1e9:.2f} GB", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(str(target)+".ranged.part")
    with temporary.open("wb") as handle:
        for start, end in ranges:
            with (parts/f"{start:012d}.part").open("rb") as source:
                for block in iter(lambda: source.read(4*1024*1024), b""):
                    handle.write(block)
    if sha(temporary) != asset["sha256"]:
        raise ValueError("Assembled artifact failed official SHA-256 check")
    temporary.replace(target)
    print("VERIFIED", asset["name"], asset["sha256"], flush=True)


if __name__ == "__main__":
    for asset in ASSETS:
        fetch(asset)
