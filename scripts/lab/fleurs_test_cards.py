"""Make the Lab's four FLEURS cards from the held-out FLEURS TEST split (never used in training or model
selection): two Urdu and two English clips of 6-9 s, at the revision the project used. Saves their
transcripts as cards (source "fleurs-test") replacing any earlier FLEURS cards in lab_cards.json, and their
original audio as "card recordings/<card number>.wav". Archives are read as a stream; nothing else is kept.
Log: fleurs_test_cards_log.txt"""
import csv
import json
import os
import sys
import tarfile
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
csv.field_size_limit(10**7)
revision = json.loads((ROOT/"reports/data/FLEURS_DATASET_SUMMARY.json").read_text(encoding="utf-8"))["revision"]
cards_path = ROOT/"dl_voice_agent/lab_cards.json"
cards = [c for c in json.loads(cards_path.read_text(encoding="utf-8")) if not str(c.get("source", "")).startswith("fleurs")]
folder = ROOT/os.getenv("DL_LAB_RECORDINGS", "card recordings")
picked = {}
for lang, cat in (("ur_pk", "ur"), ("en_us", "en")):
    tsv = hf_hub_download("google/fleurs", f"data/{lang}/test.tsv", repo_type="dataset", revision=revision,
                          local_dir=str(ROOT/"data/fleurs-text"))
    rows, seen = [], set()
    with open(tsv, encoding="utf-8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) >= 6 and r[5].isdigit() and r[0] not in seen:
                s = int(r[5])/16000
                if 6.0 <= s <= 9.0 and len(r[2].split()) >= 8:
                    seen.add(r[0])
                    rows.append(dict(id=r[0], file=r[1], raw=r[2], seconds=round(s, 1)))
    picked[lang] = rows[:2]
    for r in rows[:2]:
        print(f"{lang} test #{r['id']}  {r['seconds']} s  {r['raw']}")
new = []
for k in range(2):
    for lang, cat in (("ur_pk", "ur"), ("en_us", "en")):
        r = picked[lang][k]
        new.append({"id": f"fl-{cat}-{k+1}", "category": cat, "text": r["raw"], "source": "fleurs-test",
                    "fleurs_id": int(r["id"]), "seconds": r["seconds"], "_lang": lang, "_file": r["file"]})
start = len(cards) + 1
wanted = {(c["_lang"], c["_file"]): start + i for i, c in enumerate(new)}
cards_out = cards + [{k: v for k, v in c.items() if not k.startswith("_")} for c in new]
with open(cards_path, "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join("  " + json.dumps(c, ensure_ascii=False) for c in cards_out) + "\n]\n")
print("cards written:", len(cards_out))
fs = HfFileSystem()
for lang in ("ur_pk", "en_us"):
    need = {fn: n for (l, fn), n in wanted.items() if l == lang}
    path = f"datasets/google/fleurs@{revision}/data/{lang}/audio/test.tar.gz"
    print("streaming", path)
    with fs.open(path, "rb", block_size=8*1024*1024) as raw, tarfile.open(fileobj=raw, mode="r|gz") as tar:
        for i, member in enumerate(tar):
            name = member.name.rsplit("/", 1)[-1]
            if name in need:
                dest = folder/f"{need.pop(name)}.wav"
                dest.write_bytes(tar.extractfile(member).read())
                print(f"  saved {dest.name} from {member.name}")
                if not need:
                    break
            if i and i % 200 == 0:
                print(f"  ... {i} files read")
    if need:
        print("NOT FOUND:", need)
(ROOT/"reports/data/fleurs_test_cards.json").write_text(json.dumps(
    dict(revision=revision, split="test", cards=[{k.lstrip("_"): v for k, v in c.items()} for c in new]),
    ensure_ascii=False, indent=1), encoding="utf-8")
print("done")
