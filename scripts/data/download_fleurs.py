"""Download pinned official Urdu/English FLEURS files with integrity checks.

Only public dataset files are fetched. No account, identity or API key is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/public/fleurs"
REPO = "google/fleurs"


def checksum(path, algorithm="sha256", git_blob=False):
    value = hashlib.new(algorithm)
    if git_blob:
        value.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4*1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def valid(path, item):
    if not path.exists() or path.stat().st_size != item["size"]:
        return False
    if item.get("lfs"):
        return checksum(path) == item["lfs"]["sha256"]
    return checksum(path, "sha1", git_blob=True) == item["blobId"]


def download(item, revision):
    name = item["rfilename"]
    destination = DATA/"source"/name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not valid(destination, item):
            raise ValueError(f"Existing file failed integrity check: {name}")
        return dict(file=name, bytes=item["size"], sha256=checksum(destination), verified=True, cached=True)
    part = destination.with_name(destination.name+".part")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{revision}/{name}"
    for attempt in range(4):
        start = part.stat().st_size if part.exists() else 0
        if start == item["size"] and valid(part, item):
            break
        try:
            headers = {"Range": f"bytes={start}-"} if start else {}
            with requests.get(url, headers=headers, stream=True, timeout=(20, 40)) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("Server returned an unexpected byte range")
                    mode = "ab" if start else "wb"
                else:
                    mode = "wb"
                with part.open(mode) as handle:
                    for block in response.iter_content(1024*1024):
                        handle.write(block)
            if not valid(part, item):
                raise ValueError(f"Downloaded file failed integrity check: {name}")
            break
        except (requests.RequestException, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(min(2**attempt, 8))
    part.replace(destination)
    print(f"Verified {name} ({item['size']:,} bytes)", flush=True)
    return dict(file=name, bytes=item["size"], sha256=checksum(destination), verified=True, cached=False)


def extract_audio(archive, language, split):
    destination = DATA/"audio"/language/split
    if not destination.resolve().is_relative_to(DATA.resolve()):
        raise ValueError("Extraction must remain inside the dataset folder")
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    names_seen = set()
    with tarfile.open(archive, "r:gz") as handle:
        for member in handle:
            if member.isdir():
                continue
            name = PurePosixPath(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts or name.suffix.lower() != ".wav":
                raise ValueError(f"Unexpected archive member: {member.name}")
            if not re.fullmatch(r"[A-Za-z0-9_.-]+\.wav", name.name) or name.name in names_seen:
                raise ValueError(f"Unsafe or duplicate WAV basename: {member.name}")
            names_seen.add(name.name)
            # Original archive layouts differ; WAV basenames match the TSV field.
            target = destination/name.name
            if target.exists():
                if target.stat().st_size != member.size:
                    raise ValueError(f"Existing extraction size mismatch: {target.name}")
                count += 1
                continue
            with handle.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    metadata_file = DATA/"upstream_metadata.json"
    if metadata_file.exists():
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    else:
        response = requests.get(f"https://huggingface.co/api/datasets/{REPO}?blobs=true", timeout=30)
        response.raise_for_status()
        metadata = response.json()
        metadata_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    revision = metadata["sha"]
    allowed = {"README.md"}
    for language in ("ur_pk", "en_us"):
        for split in ("train", "dev", "test"):
            allowed.update({f"data/{language}/{split}.tsv", f"data/{language}/audio/{split}.tar.gz"})
    wanted = [row for row in metadata["siblings"] if row["rfilename"] in allowed]
    if {row["rfilename"] for row in wanted} != allowed:
        raise ValueError("Upstream metadata is missing required FLEURS files")
    for row in wanted:
        path = PurePosixPath(row["rfilename"])
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Unsafe upstream file path")
    total = sum(row["size"] for row in wanted)
    if shutil.disk_usage(DATA).free < total*2.5:
        raise OSError("Insufficient free space for downloads and extracted audio")
    report = dict(dataset=REPO, revision=revision, date="2026-11-30", license="CC-BY-4.0", expected_bytes=total,
                  languages=["ur_pk", "en_us"], files=[], failures=[], status="downloading")
    report_file = DATA/"download_report.json"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Downloading {len(wanted)} pinned files, {total/1e9:.2f} GB; revision {revision}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 6))) as pool:
        futures = {pool.submit(download, item, revision): item for item in wanted}
        while futures:
            completed, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
            for future in completed:
                item = futures.pop(future)
                try:
                    report["files"].append(future.result())
                except Exception as exc:
                    report["failures"].append(dict(file=item["rfilename"], error=str(exc)))
            received = sum(path.stat().st_size for path in (DATA/"source").rglob("*") if path.is_file())
            print(f"Progress: {received/1e9:.2f}/{total/1e9:.2f} GB, {len(report['files'])}/{len(wanted)} files verified", flush=True)
            report["received_bytes"] = received
            report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["failures"]:
        report["status"] = "incomplete"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit("Some downloads failed; retry to resume partial files")
    if args.extract:
        report["status"] = "extracting"
        report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
        counts = {}
        for language in ("ur_pk", "en_us"):
            for split in ("train", "dev", "test"):
                counts[f"{language}/{split}"] = extract_audio(DATA/f"source/data/{language}/audio/{split}.tar.gz", language, split)
                print("Extracted", language, split, counts[f"{language}/{split}"], "WAVs", flush=True)
        report["extracted_counts"] = counts
    report["status"] = "complete"
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Download complete:", DATA, flush=True)


if __name__ == "__main__":
    main()
