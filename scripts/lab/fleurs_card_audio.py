"""Fetch the original FLEURS training audio of the Lab's FLEURS cards (source "fleurs-train") and save each
as "card recordings/<card number>.wav", so the Lab can play it like a recorded reading. The audio archive is
read as a stream and only the needed clips are kept (nothing else is stored). Log: fleurs_card_audio_log.txt"""
import json
import os
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfFileSystem

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
revision = json.loads((ROOT/"reports/data/FLEURS_DATASET_SUMMARY.json").read_text(encoding="utf-8"))["revision"]
examples = json.loads((ROOT/"reports/data/fleurs_train_examples.json").read_text(encoding="utf-8"))["languages"]
cards = json.loads((ROOT/"dl_voice_agent/lab_cards.json").read_text(encoding="utf-8"))
folder = ROOT/os.getenv("DL_LAB_RECORDINGS", "card recordings")
folder.mkdir(exist_ok=True)
wanted = {}  # (language, audio file name) -> card number
for n, card in enumerate(cards, 1):
    if card.get("source") != "fleurs-train":
        continue
    lang = "ur_pk" if card["category"] == "ur" else "en_us"
    row = next(r for r in examples[lang]["examples"] if int(r["id"]) == card["fleurs_id"])
    wanted[(lang, row["file"])] = n
    print(f"card {n} ({card['id']}): {lang} {row['file']}  {row['seconds']} s")
fs = HfFileSystem()
for lang in sorted({l for l, _ in wanted}):
    need = {f: n for (l, f), n in wanted.items() if l == lang}
    path = f"datasets/google/fleurs@{revision}/data/{lang}/audio/train.tar.gz"
    print("streaming", path, flush=True)
    with fs.open(path, "rb", block_size=8*1024*1024) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
        for i, member in enumerate(tar):
            name = member.name.rsplit("/", 1)[-1]
            if name in need:
                data = tar.extractfile(member).read()
                dest = folder/f"{need.pop(name)}.wav"
                dest.write_bytes(data)
                print(f"  saved {dest.name} ({len(data)} bytes) from {member.name}")
                if not need:
                    break
            if i and i % 300 == 0:
                print(f"  ... {i} files read", flush=True)
    if need:
        print("NOT FOUND:", need)
print("done")
