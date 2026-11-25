import argparse
import csv
import json
import time
import wave

from common.paths import ROOT, project_path
from dl_voice_agent.speech import PiperTTS

LINES = {
    "ur": ["آپ کس یونیورسٹی میں پڑھنا چاہتے ہیں؟", "براہ کرم پروگرام کا نام بتائیں۔", "یہ معلومات دو ہزار ستائیس کے داخلے کے لیے ہیں۔", "مجھے اس سوال کے لیے تصدیق شدہ معلومات نہیں ملیں۔", "آپ سرکاری داخلہ ویب سائٹ دیکھ سکتے ہیں۔", "کیا آپ ریاضی کا مضمون پڑھ رہے ہیں؟", "آپ بیچلرز کرنا چاہتے ہیں یا ماسٹرز؟", "براہ کرم اپنا سوال دوبارہ کہیں۔", "آپ نے پروگرام تبدیل کیا ہے، میں سمجھ گئی ہوں۔", "کیا آپ انگریزی میں جواب سننا چاہتے ہیں؟"],
    "en": ["Which university would you like to ask about?", "Please tell me the programme name.", "This information is for the 2027 intake.", "I cannot verify that detail from this knowledge snapshot.", "Please check the official admissions page.", "Are you currently studying mathematics?", "Are you applying for a bachelor's or master's degree?", "Could you repeat your question?", "I understand you have changed the programme.", "Would you prefer an answer in Urdu?"],
    "mixed": ["آپ Computer Science میں interested ہیں؟", "کیا آپ نے IELTS test دیا ہے؟", "یہ 2027 intake کی information ہے۔", "Manchester MSc Artificial Intelligence کے بارے میں کیا جاننا ہے؟", "Leeds Data Science کا programme name confirm کریں۔", "Sheffield Software Engineering کے لیے requirements دیکھتے ہیں۔", "کیا آپ کا overall score چھ اعشاریہ پانچ ہے؟", "ہر component کا minimum score الگ check کریں۔", "آپ کی application کے لیے official source دیکھنا ہوگا۔", "اس scholarship کی approval میں verify نہیں کر سکتی۔"],
}


def main():
    parser = argparse.ArgumentParser(description="Render speech stimuli and create a blank listener rating sheet")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = project_path(args.output)
    if not output.is_relative_to(ROOT/"reports/raw"):
        parser.error("Speech/listener records belong under reports/raw/")
    output.mkdir(parents=True, exist_ok=False)
    synth = PiperTTS(ROOT/"models/ur_PK-aegis_female-medium.onnx", ROOT/"models/en_US-lessac-medium.onnx")
    rows = []
    for language, lines in LINES.items():
        for index, line in enumerate(lines):
            identifier = f"{language}-{index:02d}"
            before = time.perf_counter()
            pcm = synth._render(line)
            seconds = time.perf_counter()-before
            with wave.open(str(output/f"{identifier}.wav"), "wb") as wav:
                wav.setparams((1, 2, synth.sample_rate, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            rows.append(dict(stimulus_id=identifier, language=language, text=line, render_seconds=seconds,
                audio_seconds=len(pcm)/(2*synth.sample_rate), listener_code="", intelligibility_1_to_5="", naturalness_1_to_5="", pronunciation_1_to_5=""))
    with (output/"listener_ratings.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(stimuli=len(rows), languages=list(LINES), sample_rate=synth.sample_rate,
                   mixed_policy="Urdu voice for mixed text; English voice for English-only text", listener_study_complete=False,
                   total_render_seconds=sum(r["render_seconds"] for r in rows), timing="Whole-text render, not audible latency")
    (output/"run.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
