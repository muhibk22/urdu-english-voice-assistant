from datetime import date
import json
from urllib.parse import urlparse

from common.paths import digest


def load_corpus(path):
    rows, ids = [], set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for key in ("chunk_id", "text", "source_url", "university", "programme", "intake", "retrieved_date", "topic"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing corpus field: {key}")
        if row["chunk_id"] in ids:
            raise ValueError("Duplicate chunk ID")
        ids.add(row["chunk_id"])
        url = urlparse(row["source_url"])
        if url.scheme != "https" or not url.hostname:
            raise ValueError("Official source must have an HTTPS URL")
        date.fromisoformat(row["retrieved_date"])
        if row.get("verified") is not True:
            raise ValueError("Only source-verified passages can be indexed")
        rows.append(row)
    if not rows:
        raise ValueError("Knowledge corpus is empty")
    return rows, digest(path)
