"""Create silence and download Whisper's public English integration fixture.

These clips test plumbing only, not Pakistani-accent or semester performance.
"""
import json
import urllib.request
import wave

from common.paths import ROOT, digest


def main():
    from faster_whisper.audio import decode_audio
    directory = ROOT / "data/smoke"
    directory.mkdir(parents=True, exist_ok=True)
    source = "https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac"
    original = directory / "jfk.flac"
    if not original.exists():
        urllib.request.urlretrieve(source, original)
    samples = decode_audio(str(original), sampling_rate=16000)
    rows = []
    for name, pcm, text, group in (
        ("jfk", (samples.clip(-1, 1) * 32767).astype("<i2").tobytes(),
         "And so my fellow Americans ask not what your country can do for you ask what you can do for your country", "en"),
        ("silence", b"\x00\x00" * 16000 * 3, "", "non_speech"),
    ):
        path = directory / f"{name}.wav"
        with wave.open(str(path), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        rows.append(dict(utterance_id=f"smoke-{name}", speaker_id=f"fixture-{name}",
            recording_session_id=f"fixture-{name}", prompt_id=name,
            audio_path=path.relative_to(ROOT).as_posix(), audio_sha256=digest(path),
            transcript=text, language_group=group, split="smoke", condition="integration_fixture",
            consent_record_id="public-historical-fixture" if name == "jfk" else "generated-silence",
            reviewed=True, sample_rate=16000, duration_s=len(pcm) / 32000))
    (directory / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (directory / "provenance.json").write_text(json.dumps({"source_url": source,
        "source_sha256": digest(original), "purpose": "Integration smoke only; not semester benchmark",
        "reference": "Canonical JFK excerpt, punctuation omitted; not model-generated labels"}, indent=2), encoding="utf-8")
    print("Created data/smoke/manifest.jsonl (public English fixture and generated silence)")


if __name__ == "__main__":
    main()
