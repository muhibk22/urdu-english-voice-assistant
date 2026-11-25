"""Development cases only; final held-out questions require independent review."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    records = []
    names = [("man-cs", "Manchester BSc Computer Science"), ("man-ai", "Manchester MSc Artificial Intelligence"),
             ("lee-cs", "Leeds Computer Science BSc"), ("lee-ds", "Leeds Data Science BSc"),
             ("she-cs", "Sheffield Computer Science BSc"), ("she-se", "Sheffield Software Engineering BEng")]
    for prefix, name in names:
        for language, question in (
            ("en", f"What IELTS score does {name} require for 2027 entry?"),
            ("ur", f"{name} میں ۲۰۲۷ کے داخلے کے لیے انگریزی زبان کے امتحان کا کیا معیار ہے؟"),
            ("mixed", f"{name} کے لیے 2027 میں IELTS overall اور ہر component کا score کیا چاہیے؟"),
        ):
            records.append(dict(question_id=f"{prefix}-english-{language}", question=question, language=language,
                                answerable=True, supporting_chunk_ids=[prefix+"-english"], family=prefix+"-english"))
        records.append(dict(question_id=prefix+"-academic", question=f"What academic entry qualifications does {name} list for 2027?",
                            language="en", answerable=True, supporting_chunk_ids=[prefix+"-academic"], family=prefix+"-academic"))
    for index, (language, question) in enumerate([
        ("en", "What is the guaranteed visa approval rate for these universities?"),
        ("ur", "کیا آپ میرے داخلے کی ضمانت دے سکتے ہیں؟"),
        ("mixed", "Manchester کے لیے 2030 کی exact tuition fee کیا ہوگی؟"),
        ("en", "What is the application deadline for an unlisted medicine programme?"),
        ("ur", "میرا ویزا کب منظور ہوگا؟"),
        ("mixed", "کیا میری scholarship definitely approved ہے؟"),
    ]):
        records.append(dict(question_id=f"unknown-{index}", question=question, language=language, answerable=False,
                            supporting_chunk_ids=[], family=f"unknown-{index}"))
    with (ROOT/"knowledge/questions.dev.jsonl").open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    print(f"Saved {len(records)} development cases; no final test set created")


if __name__ == "__main__":
    main()
