"""Frozen local dense E5 index, plus explicitly labelled lexical diagnostics."""
import argparse
import hashlib
import json
import re

import numpy as np

from common.paths import project_path
from .knowledge import load_corpus


def lexical_vectors(texts, dimension=2048):
    matrix = np.zeros((len(texts), dimension), dtype=np.float32)
    for i, text in enumerate(texts):
        for token in re.findall(r"\w+", text.lower()):
            slot = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "little") % dimension
            matrix[i, slot] += 1
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)


def embedder(model_name, revision=None):
    from huggingface_hub import snapshot_download, list_repo_files, model_info
    from sentence_transformers import SentenceTransformer
    revision = revision or model_info(model_name).sha
    local_directory = project_path(f"models/embeddings/{model_name.replace('/', '--')}/{revision}")
    if (local_directory/"config.json").exists() and ((local_directory/"model.safetensors").exists() or (local_directory/"pytorch_model.bin").exists()) and (local_directory/"tokenizer_config.json").exists():
        return SentenceTransformer(str(local_directory), device="cpu"), revision
    files = list_repo_files(model_name, revision=revision)
    weights = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    directory = snapshot_download(model_name, revision=revision, local_dir=str(local_directory),
                                  allow_patterns=[weights, "*.json", "*.txt", "*.model"])
    return SentenceTransformer(directory, device="cpu"), revision


def build_index(corpus, destination, backend="e5", model_name="intfloat/multilingual-e5-small", revision=None):
    rows, checksum = load_corpus(corpus)
    if destination.exists():
        raise FileExistsError(destination)
    texts = [f"{r['university']} {r['programme']} {r['intake']} {r['topic']}: {r['text']}" for r in rows]
    if backend == "e5":
        model, revision = embedder(model_name, revision)
        vectors = model.encode(["passage: " + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
    else:
        vectors = lexical_vectors(texts)
    destination.mkdir(parents=True, exist_ok=False)
    np.save(destination / "vectors.npy", vectors)
    metadata = dict(corpus_sha256=checksum, backend=backend, model=model_name if backend == "e5" else "sha256-token-overlap",
                    revision=revision, chunk_ids=[r["chunk_id"] for r in rows])
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


class Retriever:
    def __init__(self, corpus, index):
        self.rows, checksum = load_corpus(corpus)
        self.metadata = json.loads((index / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata["corpus_sha256"] != checksum or self.metadata["chunk_ids"] != [r["chunk_id"] for r in self.rows]:
            raise ValueError("Index is stale; rebuild it for the current knowledge snapshot")
        self.vectors = np.load(index / "vectors.npy", allow_pickle=False)
        if self.vectors.ndim != 2 or len(self.vectors) != len(self.rows) or not np.isfinite(self.vectors).all():
            raise ValueError("Invalid index vectors")
        self.model = None
        if self.metadata["backend"] == "e5":
            self.model, _ = embedder(self.metadata["model"], self.metadata["revision"])

    def search(self, query, k=3, threshold=0.75, filters=None):
        if k < 1:
            raise ValueError("k must be positive")
        vector = self.model.encode(["query: " + query], normalize_embeddings=True, show_progress_bar=False) if self.model else lexical_vectors([query])
        scores = (self.vectors @ vector[0]).tolist()
        matches = []
        for i in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
            if filters and any(self.rows[i].get(key) != value for key, value in filters.items()):
                continue
            if scores[i] >= threshold:
                matches.append({**self.rows[i], "score": scores[i]})
            if len(matches) >= k:
                break
        return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="knowledge/passages.jsonl")
    parser.add_argument("--output", default="knowledge/index/e5-v1")
    parser.add_argument("--backend", choices=("e5", "lexical"), default="e5")
    parser.add_argument("--revision")
    args = parser.parse_args()
    print(json.dumps(build_index(project_path(args.corpus), project_path(args.output), args.backend, revision=args.revision), indent=2))


if __name__ == "__main__":
    main()
