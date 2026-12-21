"""Read text, DOCX and PDF pages. Offsets always refer to the extracted string."""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "documents"
SUFFIXES = {".txt", ".pdf", ".docx"}
MAX_BYTES = 10_000_000


@dataclass(frozen=True)
class Source:
    name: str
    text: str
    page: int | None = None

    @property
    def source_id(self):
        return f"{self.name}#page={self.page}" if self.page else self.name


@dataclass(frozen=True)
class Passage:
    source: Source
    start: int
    end: int

    @property
    def text(self):
        return self.source.text[self.start : self.end]

    @property
    def chunk_id(self):
        return f"{self.source.source_id}@{self.start}-{self.end}"

    def location(self, start, end):
        text = self.source.text
        return {
            "source": self.source.name,
            "page": self.source.page,
            "source_id": self.source.source_id,
            "chunk_id": self.chunk_id,
            "start": start,
            "end": end,
            "line_start": text.count("\n", 0, start) + 1,
            "line_end": text.count("\n", 0, end) + 1,
        }


def _docx_lines(container):
    from docx.table import Table

    for block in container.iter_inner_content():
        if isinstance(block, Table):
            for row in block.rows:
                yield "\t".join(cell.text for cell in row.cells)
        else:
            yield block.text


def read_file(name: str, data: bytes):
    """Return independent sources and nonfatal, safe-to-display diagnostics."""
    suffix = Path(name).suffix.lower()
    if not data or len(data) > MAX_BYTES:
        return [], [f"{name} is empty or exceeds 10 MB."]
    try:
        if suffix == ".txt":
            sources = [
                Source(name, data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n"))
            ]
        elif suffix == ".pdf":
            import pdfplumber

            with pdfplumber.open(BytesIO(data)) as pdf:
                if len(pdf.pages) > 100:
                    return [], [f"{name} exceeds the 100-page limit."]
                sources = [
                    Source(name, page.extract_text() or "", i)
                    for i, page in enumerate(pdf.pages, 1)
                ]
        elif suffix == ".docx":
            from docx import Document

            with ZipFile(BytesIO(data)) as package:
                if sum(i.file_size for i in package.infolist()) > 50_000_000:
                    return [], [f"{name} expands beyond 50 MB."]
            sources = [Source(name, "\n".join(_docx_lines(Document(BytesIO(data)))))]
        else:
            return [], [f"Unsupported format for {name}."]
    except UnicodeDecodeError:
        return [], [f"Save {name} as UTF-8 text."]
    except Exception:
        # Third-party parsers use different exceptions for damaged and encrypted files.
        return [], [f"Could not parse {name}. Try an unencrypted text export."]
    readable = [s for s in sources if s.text.strip()]
    if not readable:
        return [], [f"No text extracted from {name}. Scans need OCR first."]
    warnings = (
        [f"Skipped blank or image-only pages in {name}."] if len(readable) < len(sources) else []
    )
    return readable, warnings


def load_documents(directory=DEFAULT_DIR):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Choose a readable document directory with --docs.")
    docs, warnings = [], []
    for path in sorted(directory.iterdir(), key=lambda p: p.name):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in SUFFIXES:
            continue
        try:
            if path.stat().st_size > MAX_BYTES:
                warnings.append(f"{path.name} exceeds 10 MB.")
                continue
            sources, notes = read_file(path.name, path.read_bytes())
            docs.extend(sources)
            warnings.extend(notes)
        except OSError:
            warnings.append(f"Could not read {path.name}.")
    return docs, warnings


def chunk_text(source: Source, size=500, overlap=100):
    """Prefer a natural boundary. Only split a word longer than the chunk limit."""
    if not 0 <= overlap < size:
        raise ValueError("Set 0 <= overlap < size.")
    text = source.text
    start = 0
    chunks = []
    while start < len(text):
        while start < len(text) and text[start].isspace():
            start += 1
        if start == len(text):
            break
        limit = min(start + size, len(text))
        end = limit
        if limit < len(text) and not text[limit].isspace():
            window = text[start:limit]
            for pattern, min_length in [
                (r"\n\s*\n", size // 2),
                (r"(?<=[.!?])\s+", size // 2),
                (r"\s+", 1),
            ]:
                boundaries = [
                    m.start()
                    for m in re.finditer(pattern, window)
                    if m.start() >= max(1, min_length)
                ]
                if boundaries:
                    end = start + boundaries[-1]
                    break
        while end > start and text[end - 1].isspace():
            end -= 1
        # Discard an overlap-only prefix if it crowds out the next complete token.
        if chunks and end <= chunks[-1].end:
            start = chunks[-1].end
            continue
        chunks.append(Passage(source, start, end))
        if end == len(text) or limit == len(text):
            break
        if not text[end].isspace():
            start = end
            continue
        # Prefer a full word at the overlap start, and always make progress.
        start = max(start + 1, end - overlap)
        while start < end and not text[start - 1].isspace():
            start += 1
    return chunks
