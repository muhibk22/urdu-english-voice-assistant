import argparse
import json
import numpy as np

from common.paths import project_path


ACCEPTED = {"audible", "playback_start"}


def summarize(rows):
    valid, failures = [], 0
    boundaries = sorted({r.get("boundary") for r in rows if r.get("status") == "ok"})
    if len(boundaries) > 1:
        raise ValueError("Do not mix latency boundaries in one summary")
    for row in rows:
        if row.get("status") != "ok":
            failures += 1
            continue
        if row.get("boundary") not in ACCEPTED:
            raise ValueError("Use audible or playback_start boundaries; generated PCM is not audible latency")
        delta = float(row["first_audible_s"])-float(row["speech_end_s"])
        if not np.isfinite(delta) or delta < 0:
            raise ValueError("Invalid latency timestamps")
        if row.get("warm", False):
            valid.append(delta)
    return dict(boundary=boundaries[0] if boundaries else None, warmed_successes=len(valid), failures=failures, total=len(rows),
                p50_s=float(np.percentile(valid, 50)) if valid else None,
                p95_s=float(np.percentile(valid, 95)) if valid else None,
                note="Cold successes excluded from warmed percentiles; failures retained in counts")


def main():
    parser = argparse.ArgumentParser(description="Summarize externally measured audible boundaries")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = [json.loads(s) for s in project_path(args.input).read_text(encoding="utf-8").splitlines() if s.strip()]
    result = summarize(rows)
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
