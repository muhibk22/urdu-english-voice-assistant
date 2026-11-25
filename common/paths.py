"""Repository root, path containment and file hashing."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    """Resolve a repository-relative path, refusing anything outside the repository."""
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Paths must stay inside the project directory")
    return path


def digest(path):
    """Streamed SHA-256 of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
