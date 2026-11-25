import argparse
import csv
import json
from collections import defaultdict

from common.paths import project_path


def main():
    parser = argparse.ArgumentParser(description="Aggregate actual listener ratings for generated TTS stimuli")
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    groups, seen = defaultdict(list), set()
    with project_path(args.ratings).open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            identity = (row["stimulus_id"], row["listener_code"])
            if not row["listener_code"].strip() or identity in seen:
                raise ValueError("Missing listener code or duplicate listener/stimulus")
            seen.add(identity)
            ratings = {field: int(row[field]) for field in ("intelligibility_1_to_5", "naturalness_1_to_5", "pronunciation_1_to_5")}
            if any(not 1 <= value <= 5 for value in ratings.values()):
                raise ValueError("Ratings must be integers from 1 to 5")
            groups[row["language"]].append({**ratings, "listener_code": row["listener_code"]})
    if not groups:
        raise ValueError("No completed ratings")
    result = {language: dict(rating_rows=len(rows), listeners=len({r["listener_code"] for r in rows}),
        means={field: sum(r[field] for r in rows)/len(rows) for field in ("intelligibility_1_to_5", "naturalness_1_to_5", "pronunciation_1_to_5")})
        for language, rows in groups.items()}
    with project_path(args.output).open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
