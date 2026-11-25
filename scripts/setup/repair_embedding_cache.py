"""Copy completed public model downloads into a symlink-free local directory."""
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


def main():
    cache = ROOT/"models/embeddings/models--intfloat--multilingual-e5-small"
    source = cache/"snapshots"/REVISION
    target = ROOT/"models/embeddings/intfloat--multilingual-e5-small"/REVISION
    target.mkdir(parents=True, exist_ok=True)
    for name in ("model.safetensors", "modules.json", "sentence_bert_config.json", "sentencepiece.bpe.model", "special_tokens_map.json", "tokenizer.json", "1_Pooling/config.json"):
        destination = target/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/name, destination)
    shutil.copyfile(cache/"blobs/60a2a84020f1d74cc53ea9e8c4e91cf4af6c2b68", target/"config.json")
    url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/tokenizer_config.json"
    with urllib.request.urlopen(url, timeout=30) as response:
        (target/"tokenizer_config.json").write_bytes(response.read())
    print(target)


if __name__ == "__main__":
    main()
