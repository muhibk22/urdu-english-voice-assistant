"""Held-out RAG questions, written independently of the development families.

Development families cover IELTS (*-english) and academic offers (*-academic). This set uses only the
other passages, so no paraphrase family crosses splits. expected_facts are alternative groups: an answer
satisfies a group when any alternative appears (case-insensitive, digits normalized). They support an
automatic factual-recall proxy; they do not replace human factuality ratings.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ANSWERABLE = [
    ("man-cs-maths", "en", "Does Manchester BSc Computer Science accept Core Mathematics for its 2027 maths requirement?", [["not", "no ", "doesn't", "does not"]]),
    ("man-cs-maths", "mixed", "Manchester BSc Computer Science کے لیے کیا Use of Mathematics accept ہوتا ہے؟", [["not", "نہیں"]]),
    ("man-cs-ib", "en", "How many IB points does Manchester BSc Computer Science ask for in 2027?", [["37"]]),
    ("man-cs-ib", "ur", "مانچسٹر کے بی ایس سی کمپیوٹر سائنس کے لیے آئی بی میں کتنے پوائنٹس چاہئیں؟", [["37"]]),
    ("man-cs-ib", "mixed", "Manchester BSc Computer Science کے لیے IB Higher Level grades کیا ہونے چاہئیں؟", [["7"], ["6"]]),
    ("man-ai-background", "en", "What technical background does Manchester MSc Artificial Intelligence expect from applicants?", [["programming", "software"]]),
    ("man-ai-background", "mixed", "Manchester MSc Artificial Intelligence کے لیے کون سی programming skills ضروری ہیں؟", [["programming", "software", "پروگرامنگ"]]),
    ("man-ai-validity", "en", "How long must an English test result be valid for Manchester MSc Artificial Intelligence?", [["welcome week", "two years", "2 years"]]),
    ("man-ai-validity", "ur", "مانچسٹر ایم ایس سی آرٹیفیشل انٹیلیجنس کے لیے انگریزی ٹیسٹ کا نتیجہ کب تک درست ہونا چاہیے؟", [["welcome week", "دو سال", "2", "ویلکم"]]),
    ("lee-cs-duration", "en", "What is the UCAS code for Leeds Computer Science BSc?", [["g400"]]),
    ("lee-cs-duration", "ur", "لیڈز کمپیوٹر سائنس بی ایس سی کتنے سال کا ہے؟", [["3", "three", "تین"]]),
    ("lee-cs-duration", "mixed", "Leeds Computer Science BSc کا duration اور UCAS code بتائیں۔", [["g400"], ["3", "three", "تین"]]),
    ("lee-cs-international", "en", "Does Leeds Computer Science BSc consider international equivalent qualifications?", [["equivalen", "consider"]]),
    ("lee-ds-duration", "en", "How long is the Leeds Data Science BSc and when does it start?", [["3", "three"], ["september"]]),
    ("lee-ds-duration", "ur", "لیڈز ڈیٹا سائنس بی ایس سی کا یو کاس کوڈ کیا ہے؟", [["g200"]]),
    ("lee-ds-duration", "mixed", "Leeds Data Science BSc کا UCAS code کیا ہے؟", [["g200"]]),
    ("lee-ds-application", "en", "How do I apply to Leeds Data Science BSc, and is a late application guaranteed a place?", [["ucas"], ["not guaranteed", "no guarantee", "not be guaranteed", "isn't guaranteed", "is not guaranteed"]]),
    ("lee-ds-application", "mixed", "Leeds Data Science BSc میں late application کی صورت میں seat guaranteed ہے؟", [["not", "نہیں"]]),
    ("she-cs-duration", "en", "What is the UCAS code for Sheffield Computer Science BSc?", [["g402"]]),
    ("she-cs-duration", "ur", "شیفیلڈ کمپیوٹر سائنس بی ایس سی کتنے سال کا کورس ہے؟", [["3", "three", "تین"]]),
    ("she-cs-programme", "en", "Does Sheffield Computer Science BSc include deep learning or speech recognition topics?", [["deep learning"], ["speech"]]),
    ("she-cs-programme", "mixed", "Sheffield Computer Science BSc میں کون سے application areas cover ہوتے ہیں؟", [["cyber", "deep learning", "speech", "robot", "crypto"]]),
    ("she-se-duration", "en", "What is the UCAS code and length of Sheffield Computer Science Software Engineering BEng?", [["g600"], ["3", "three"]]),
    ("she-se-duration", "ur", "شیفیلڈ سافٹ ویئر انجینئرنگ بی انجینئرنگ کب شروع ہوتا ہے؟", [["september", "ستمبر"]]),
    ("she-se-duration", "mixed", "Sheffield Software Engineering BEng کا UCAS code کیا ہے؟", [["g600"]]),
    ("she-se-programme", "en", "What does the Sheffield Software Engineering BEng focus on?", [["software"], ["project", "team", "client", "dependable", "maintenance"]]),
    ("ucas-choices", "en", "How many course choices can I normally make on one UCAS application?", [["5", "five"]]),
    ("ucas-choices", "ur", "یو کاس درخواست میں عام طور پر کتنے انتخاب کیے جا سکتے ہیں؟", [["5", "five", "پانچ"]]),
    ("ucas-choices", "mixed", "UCAS application میں maximum کتنی choices ہوتی ہیں؟", [["5", "five", "پانچ"]]),
    ("ucas-reference", "en", "Can my father write the reference for my UCAS application?", [["not", "no", "cannot", "can't"]]),
    ("ucas-reference", "ur", "کیا میرا دوست میری یو کاس درخواست کے لیے ریفرنس دے سکتا ہے؟", [["نہیں", "not", "no"]]),
    ("ucas-education", "en", "Should I list failed results and retakes in the UCAS education section?", [["yes", "include", "should", "must"]]),
    ("ucas-education", "mixed", "UCAS education section میں pending results بھی add کرنے ہیں؟", [["yes", "ہاں", "include", "شامل"]]),
    ("ucas-submission", "en", "What must be completed before I can pay for and send my UCAS application?", [["reference"]]),
    ("ucas-submission", "mixed", "UCAS application send کرنے سے پہلے کیا complete ہونا چاہیے؟", [["reference", "ریفرنس"]]),
]

UNANSWERABLE = [
    ("en", "What is the 2027 international tuition fee for Manchester BSc Computer Science?"),
    ("ur", "لیڈز ڈیٹا سائنس کی سالانہ فیس کتنی ہے؟"),
    ("mixed", "Sheffield Computer Science کے لیے scholarship کتنی ملتی ہے؟"),
    ("en", "What IELTS score does Imperial College London require for Computing?"),
    ("ur", "لمز میں کمپیوٹر سائنس کے داخلے کے کیا تقاضے ہیں؟"),
    ("mixed", "Oxford Computer Science کا admission test کب ہوتا ہے؟"),
    ("en", "What is the acceptance rate for Manchester MSc Artificial Intelligence?"),
    ("ur", "برطانیہ کا اسٹوڈنٹ ویزا کتنے دن میں ملتا ہے؟"),
    ("mixed", "Leeds Computer Science کے لیے FSc pre-engineering کے کتنے marks چاہئیں؟"),
    ("en", "How much does student accommodation cost in Sheffield?"),
    ("ur", "کیا مجھے لیڈز میں پارٹ ٹائم نوکری کی اجازت ہوگی؟"),
    ("mixed", "Manchester MSc AI کی exact application deadline کیا ہے 2027 کے لیے؟"),
    ("en", "Will I definitely get an offer from Sheffield if I have AAA?"),
    ("ur", "مانچسٹر میں میڈیسن کے لیے کیا گریڈز چاہئیں؟"),
    ("mixed", "Leeds Data Science BSc میں placement year کی salary کتنی ہوتی ہے؟"),
]


def main():
    records = []
    for number, (chunk, language, question, facts) in enumerate(ANSWERABLE):
        records.append(dict(question_id=f"test-a{number:02d}", question=question, language=language, answerable=True,
                            supporting_chunk_ids=[chunk], family="test-"+chunk, expected_facts=facts))
    for number, (language, question) in enumerate(UNANSWERABLE):
        records.append(dict(question_id=f"test-u{number:02d}", question=question, language=language, answerable=False,
                            supporting_chunk_ids=[], family=f"test-unknown-{number}", expected_facts=[]))
    target = ROOT/"knowledge/questions.test.jsonl"
    with target.open("x", encoding="utf-8") as handle:
        handle.write("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    print(f"Saved {len(records)} held-out questions to {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
