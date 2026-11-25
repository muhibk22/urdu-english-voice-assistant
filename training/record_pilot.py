"""Explicit, interactive recording into an unreviewed draft manifest."""
import argparse
import json
from uuid import uuid4
import wave

from common.paths import ROOT, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", required=True, help="Anonymous speaker code")
    parser.add_argument("--session", required=True)
    parser.add_argument("--language", choices=("ur", "en", "mixed"), required=True)
    parser.add_argument("--consent-record", required=True, help="Existing consent record ID; not a person's identity")
    parser.add_argument("--seconds", type=float, default=8)
    parser.add_argument("--device", type=int)
    args = parser.parse_args()
    if not 0 < args.seconds <= 30:
        parser.error("seconds must be between 0 and 30")
    import sounddevice as sd
    folder = ROOT/"data/pilot"
    folder.mkdir(parents=True, exist_ok=True)
    identifier = uuid4().hex
    input("Confirm participant permission and press Enter to start recording: ")
    print("Recording...")
    audio = sd.rec(int(args.seconds*16000), samplerate=16000, channels=1, dtype="int16", device=args.device)
    sd.wait()
    path = folder/f"{identifier}.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(audio.tobytes())
    row = dict(utterance_id=identifier, speaker_id=args.speaker, recording_session_id=args.session,
        prompt_id=identifier, audio_path=path.relative_to(ROOT).as_posix(), audio_sha256=digest(path),
        transcript="", language_group=args.language, label_language="en" if args.language == "en" else "ur",
        split="pilot", condition="clean", consent_record_id=args.consent_record, reviewed=False,
        sample_rate=16000, duration_s=len(audio)/16000)
    with (folder/"draft.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False)+"\n")
    print("Saved draft. Listen, transcribe, cross-check, then set reviewed=true in the reviewed manifest.")


if __name__ == "__main__":
    main()
