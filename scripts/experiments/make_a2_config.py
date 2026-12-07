"""Write the A2 configuration: identical to clean run 002 except the augmented training manifest.

Run 002 is the matched clean control (same original weights, seed, optimizer, precision, batch,
accumulation, learning rate, warmup, 500 updates and 50-step development evaluation).
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT/"configs/fleurs-a1-run-002.json"
TARGET = ROOT/"configs/fleurs-a2-run-001.json"
MANIFEST = "data/a2-fleurs-001/manifest.jsonl"


def main():
    if TARGET.exists():
        print(f"{TARGET.relative_to(ROOT)} already exists; keeping it")
        return
    control = json.loads(CONTROL.read_text(encoding="utf-8"))
    manifest = ROOT/MANIFEST
    provenance = json.loads((manifest.parent/"provenance.json").read_text(encoding="utf-8"))
    if provenance["source_sha256"] != control["expected_manifest_sha256"]:
        raise ValueError("A2 data was not derived from the frozen FLEURS manifest used by the control")
    config = {**control, "manifest": MANIFEST,
              "expected_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
              "output": "checkpoints/fleurs-a2-augmented-run-001", "report_directory": "reports/fleurs-a2-001",
              "condition": "A2", "matched_control": "configs/fleurs-a1-run-002.json",
              "augmentation": {"seed": provenance["seed"], "noise_sha256": provenance["noise_sha256"],
                               "policy": "40% clean; gain -6..+6 dB; time stretch 0.9..1.1 (30 s cap); DEMAND training noise 10..20 dB SNR"}}
    differing = sorted(k for k in set(config) | set(control) if config.get(k) != control.get(k))
    allowed = {"manifest", "expected_manifest_sha256", "output", "report_directory", "condition", "matched_control", "augmentation"}
    if set(differing) - allowed:
        raise ValueError(f"A2 must differ from the control only in data/output fields: {differing}")
    with TARGET.open("x", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)
    print(json.dumps(dict(written=str(TARGET.relative_to(ROOT)), differs_from_control_in=differing), indent=2))


if __name__ == "__main__":
    main()
