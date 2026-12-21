import random
from io import BytesIO

import pytest
from docx import Document
from reportlab.pdfgen.canvas import Canvas

from rag.documents import Source, chunk_text, load_documents, read_file
from rag.retrieval import Index


@pytest.mark.parametrize("length", [0, 1, 400, 401, 450, 500, 501, 802, 900, 951, 1600])
def test_edges(length):
    source = Source("repeat.txt", "a" * length)
    chunks = chunk_text(source)
    if length <= 500:
        assert len(chunks) == int(length > 0)
    assert "".join(p.text for p in chunks) == source.text
    assert all(len(p.text) <= 500 for p in chunks)


def test_sizes_and_randomized_invariants():
    randomizer = random.Random(0)
    for _ in range(300):
        size = randomizer.randint(5, 100)
        text = " ".join(
            randomizer.choice(["red", "word.", "yes", "\n\n", "hello", "?", "green", "  "])
            for _ in range(36)
        )
        chunks = chunk_text(Source("case.txt", text), size, randomizer.randrange(size))
        end = 0
        for p in chunks:
            assert p.end > end
            assert 0 < len(p.text) <= size
            assert not text[end : p.start].strip()
            assert not p.start or text[p.start - 1].isspace()
            assert p.end == len(text) or text[p.end].isspace()
            end = p.end
        assert not text[end:].strip()


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (500, 500), (5, 6), (10, -1)])
def test_illegal_overlap(size, overlap):
    with pytest.raises(ValueError):
        chunk_text(Source("bad", "a"), size, overlap)


def test_example_offsets():
    docs, notes = load_documents()
    assert not notes
    for s in docs:
        chunks = chunk_text(s)
        assert len({p.chunk_id for p in chunks}) == len(chunks)
        for p in chunks:
            assert p.text == s.text[p.start : p.end]
            assert not p.text.endswith("predictin")
            assert p.end == len(s.text) or s.text[p.end].isspace()


def test_txt_order_malformed_and_line_endings(tmp_path):
    for name, data in [
        ("z.txt", b"Second"),
        ("a.TXT", b"First\r\nNext"),
        ("invalid.txt", b"\xff"),
        ("empty.txt", b"  "),
        ("test.exe", b"ignore"),
    ]:
        (tmp_path / name).write_bytes(data)
    docs, notes = load_documents(tmp_path)
    assert [s.name for s in docs] == ["a.TXT", "z.txt"] and docs[0].text == "First\nNext"
    assert len(notes) == 2
    with pytest.raises(ValueError):
        load_documents(tmp_path / "missing")
    for name in ["a.pdf", "a.docx", "a.png"]:
        assert not read_file(name, b"invalid")[0]
    for sources in [[], [Source("a", "and or the")]]:
        with pytest.raises(ValueError):
            Index(sources)


def test_pdf_page_positions_and_docx_tables():
    buf = BytesIO()
    canvas = Canvas(buf)
    canvas.showPage()
    canvas.drawString(72, 650, "A violet umbrella.")
    canvas.save()
    docs, notes = read_file("tiny.pdf", buf.getvalue())
    assert notes
    item = Index(docs).search("violet")[0].record()
    assert item["page"] == 2 and item["text"] == "A violet umbrella."
    doc = Document()
    doc.add_paragraph("A")
    doc.add_table(rows=1, cols=1).cell(0, 0).text = "B"
    doc.add_paragraph("C")
    f = BytesIO()
    doc.save(f)
    docs, notes = read_file("tiny.docx", f.getvalue())
    assert docs[0].text == "A\nB\nC" and not notes
