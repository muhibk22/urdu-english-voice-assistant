"""Write the dated source-checked starter corpus; no live scrape is implied."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ("man-cs", "University of Manchester", "BSc Computer Science", "https://www.manchester.ac.uk/study/undergraduate/courses/2027/00560/bsc-computer-science/entry-requirements/", [
        ("academic", "For 2027 entry the standard A-level offer is A*AA, with A* in Mathematics and at least one of Computer Science, Further Mathematics, Biology, Chemistry or Physics."),
        ("maths", "Mathematics must have a substantial pure component; Core Mathematics and Use of Mathematics do not satisfy the stated requirement."),
        ("english", "The IELTS route requires overall 6.5 and at least 6.5 in every subskill. Alternative English qualifications have separate conditions."),
        ("ib", "The IB route requires 37 points, Higher Level grades 7,6,6 including 7 in Mathematics: Analysis and Approaches, and at least one Higher Level science.")]),
    ("man-ai", "University of Manchester", "MSc Artificial Intelligence", "https://www.manchester.ac.uk/study/masters/courses/list/21574/msc-artificial-intelligence/entry-requirements/", [
        ("academic", "Typical successful applicants have a UK first-class honours degree averaging 70%, or overseas equivalent, in Computer Science with at least half of the degree content in Computer Science."),
        ("background", "Applicants need a strong computing background, including programming and software-development skills. This course uses selective staged admissions."),
        ("english", "The IELTS route requires overall 7.0 and each subskill at least 6.5. Alternative recognised English qualifications are listed separately."),
        ("validity", "English test evidence must be valid on the first day of Welcome Week; some tests are valid for two years from the test date.")]),
    ("lee-cs", "University of Leeds", "Computer Science BSc", "https://courses.leeds.ac.uk/3260/computer-science-bsc", [
        ("academic", "The standard 2027 A-level offer is AAA with Mathematics. A science A-level also requires a pass in its practical component."),
        ("english", "The IELTS route is overall 6.0 with each section at least 5.5; alternative English-equivalence routes are listed separately."),
        ("duration", "For 2027 entry this on-campus BSc is three years full time, with UCAS code G400. Placement and study-abroad options are listed."),
        ("international", "International equivalent qualifications are considered. Check country-specific equivalence with admissions rather than assuming a universal A-level conversion.")]),
    ("lee-ds", "University of Leeds", "Data Science BSc", "https://courses.leeds.ac.uk/j747/data-science-bsc", [
        ("academic", "The 2027 offer range is AAA to AAB, with at least A in Mathematics. Lower offers depend on specified Further Mathematics, AS Further Mathematics or additional-qualification conditions; check the full route."),
        ("english", "The IELTS route is overall 6.0 with each section at least 5.5. Other listed English qualifications are alternatives."),
        ("duration", "The 2027 course is an on-campus, three-year full-time BSc starting in September, with UCAS code G200."),
        ("application", "Apply through UCAS and check its deadline. Late applications may be considered depending on availability; a place is not guaranteed.")]),
    ("she-cs", "University of Sheffield", "Computer Science BSc", "https://sheffield.ac.uk/undergraduate/courses/2027/computer-science-bsc", [
        ("academic", "For 2027-28 entry the standard routes are AAA including Mathematics, or AAB with A in Mathematics and B in Computer Science. Contextual offers have separate conditions."),
        ("english", "The IELTS route requires overall 6.5 with each component at least 6.0; the page also lists GCSE English and alternative acceptable qualifications."),
        ("duration", "This BSc lasts three years full time, starts in September and has UCAS code G402."),
        ("programme", "The course covers computing theory and practical skills, with application areas including cybersecurity, deep learning, speech recognition, cryptography and robotics.")]),
    ("she-se", "University of Sheffield", "Computer Science Software Engineering BEng", "https://sheffield.ac.uk/undergraduate/courses/2027/computer-science-software-engineering-beng", [
        ("academic", "For 2027-28 the standard routes are AAA including Mathematics, or AAB with A in Mathematics and B in Computer Science. Contextual and additional-qualification routes have separate conditions."),
        ("english", "The IELTS route requires overall 6.5 with each component at least 6.0; other acceptable English qualifications are listed."),
        ("duration", "This BEng is three years full time with a September start and UCAS code G600."),
        ("programme", "The programme addresses dependable software design and maintenance, alongside project management, teamwork and practical client-facing development.")]),
    ("ucas", "UCAS", "Undergraduate application guidance", "https://www.ucas.com/applying/applying-to-university/filling-in-your-ucas-application", [
        ("education", "Enter previous and current qualifications from secondary school onwards, including unsuccessful results, pending results and retakes. Use actual qualification titles rather than substituted equivalences."),
        ("reference", "Applications need a reference from an appropriate person who is not a family member, friend or partner. Obtain permission before providing referee details."),
        ("choices", "An application normally allows up to five choices, including different courses at the same institution; some subjects have additional restrictions."),
        ("submission", "Complete the mandatory sections and obtain the reference before paying and sending the application. Optional uploaded documents do not replace answers to application questions.")]),
]


def main():
    directory = ROOT / "knowledge"
    directory.mkdir(exist_ok=True)
    rows, sources = [], []
    for prefix, university, programme, url, passages in SOURCES:
        sources.append(dict(source_id=prefix, source_url=url, title=f"{university} {programme}",
            retrieved_date="2026-11-25", intake="2027", kind="source-checked paraphrased notes",
            review_status="Checked against official pages; second team review pending"))
        for topic, text in passages:
            rows.append(dict(chunk_id=f"{prefix}-{topic}", text=text, source_url=url, university=university,
                programme=programme, intake="2027", campus="As specified on official course page",
                retrieved_date="2026-11-25", topic=topic, verified=True, source_id=prefix,
                content_kind="paraphrased source summary"))
    for name, records in (("passages.jsonl", rows), ("sources.jsonl", sources)):
        path = directory/name
        with path.open("x", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))
    print(f"Saved {len(rows)} passages from {len(sources)} official pages")


if __name__ == "__main__":
    main()
