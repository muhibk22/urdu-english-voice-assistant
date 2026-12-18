"""Download the FLEURS training transcript lists (text only, no audio) for Urdu and English at the revision
the project trained on, and print a few short examples. Output: reports/data/fleurs_train_examples.json"""
import csv
import json
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
sys.stdout.reconfigure(encoding="utf-8")
csv.field_size_limit(10**7)
summary = json.loads((ROOT/"reports/data/FLEURS_DATASET_SUMMARY.json").read_text(encoding="utf-8"))
revision = summary["revision"]
out = {"revision": revision, "languages": {}}
for lang in ("ur_pk", "en_us"):
    path = hf_hub_download("google/fleurs", f"data/{lang}/train.tsv", repo_type="dataset", revision=revision,
                           local_dir=str(ROOT/"data/fleurs-text"))
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(r) >= 6 and r[5].isdigit():
                rows.append(dict(id=r[0], file=r[1], raw=r[2], normalized=r[3], seconds=round(int(r[5])/16000, 1),
                                 gender=r[6] if len(r) > 6 else None))
    out["languages"][lang] = dict(rows=len(rows), examples=[r for r in rows if 4 <= r["seconds"] <= 12][:12])
    print(lang, len(rows), "rows")
    for r in out["languages"][lang]["examples"][:6]:
        print(f"  {r['seconds']:>5} s  {r['raw']}")
dest = ROOT/"reports/data/fleurs_train_examples.json"
dest.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", dest)
