"""Create the ignored .env from .env.example, or add missing local-LLM settings to an existing one.

Existing values (including any API keys or a provider the user chose) are never changed.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    target, example = ROOT/".env", ROOT/".env.example"
    template = example.read_text(encoding="utf-8").splitlines()
    if not target.exists():
        target.write_text("\n".join(template)+"\n", encoding="utf-8")
        print(".env created from .env.example (Ollama qwen2.5:7b)")
        return
    lines = target.read_text(encoding="utf-8").splitlines()
    present = {line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip() for line in lines if "=" in line and not line.lstrip().startswith("#")}
    added = []
    for line in template:
        if "=" in line and not line.lstrip().startswith("#"):
            key = line.split("=", 1)[0].strip()
            if key not in present:
                lines.append(line)
                added.append(key)
    if present.get("DL_LLM_MODEL", "") == "" and "DL_LLM_MODEL" in present:
        lines = ["DL_LLM_PROVIDER=ollama" if l.startswith("DL_LLM_PROVIDER=") else "DL_LLM_MODEL=qwen2.5:7b" if l.startswith("DL_LLM_MODEL=") else l for l in lines]
        added.append("DL_LLM_PROVIDER/DL_LLM_MODEL (were empty)")
    target.write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(f".env kept; added: {', '.join(added) or 'nothing'}")


if __name__ == "__main__":
    main()
