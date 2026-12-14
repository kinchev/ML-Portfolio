"""Load documents and create deterministic, source-labelled chunks."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str


def chunk_text(source: str, text: str, max_chars: int = 900, overlap_words: int = 20) -> list[Chunk]:
    if max_chars < 100:
        raise ValueError("max_chars must be at least 100")
    words = text.split()
    chunks: list[Chunk] = []
    start = 0
    while start < len(words):
        end = start
        length = 0
        while end < len(words) and (length + len(words[end]) + int(end > start) <= max_chars or end == start):
            length += len(words[end]) + int(end > start)
            end += 1
        chunks.append(Chunk(f"{source}#{len(chunks) + 1}", source, " ".join(words[start:end])))
        if end == len(words):
            break
        start = max(start + 1, end - overlap_words)
    return chunks


def load_chunks(directory: Path, max_chars: int = 900) -> list[Chunk]:
    """Read Markdown, text, and PDFs below directory; keep source paths relative."""
    directory = directory.resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"Document directory does not exist: {directory}")
    chunks: list[Chunk] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        source = str(path.relative_to(directory))
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            reader = PdfReader(path)
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_text(source, text, max_chars=max_chars))
    if not chunks:
        raise ValueError(f"No readable document text found in {directory}")
    return chunks
