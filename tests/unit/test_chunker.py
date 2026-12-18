from pathlib import Path

import pytest

from app.ingestion.chunker import chunk_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "data" / "docs"


def test_chunker_splits_by_headings_and_preserves_exact_offsets() -> None:
    content = (
        "# Main Policy\n\n"
        "Intro paragraph before section one.\n\n"
        "## Section One\n\n"
        "First section body with code `ERR_VPN_403`.\n\n"
        "## Section Two\n\n"
        "Second section body with Unicode — €100 and café.\n"
    )

    chunks = chunk_markdown("doc-test-001", content, max_chars=200, overlap_chars=20)

    assert len(chunks) == 3
    assert chunks[0].text.startswith("# Main Policy")
    assert chunks[1].text.startswith("## Section One")
    assert chunks[2].text.startswith("## Section Two")

    for idx, chunk in enumerate(chunks):
        assert chunk.doc_id == "doc-test-001"
        assert chunk.chunk_id == f"doc-test-001::chunk_{idx}"
        assert 0 <= chunk.start_offset < chunk.end_offset <= len(content)
        assert content[chunk.start_offset : chunk.end_offset] == chunk.text


def test_chunker_subdivides_long_section_with_overlap_and_exact_offsets() -> None:
    section = "## Long Section\n\n" + " ".join(f"sentence-{i:03d}." for i in range(40))
    chunks = chunk_markdown("doc-long", section, max_chars=120, overlap_chars=30)

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.text) <= 120
        assert section[chunk.start_offset : chunk.end_offset] == chunk.text

    # Adjacent chunks in a subdivided section should overlap in character offsets
    assert chunks[1].start_offset < chunks[0].end_offset


def test_chunker_exact_offsets_across_all_sample_corpus_docs() -> None:
    md_files = sorted(DOCS_DIR.glob("*.md"))
    assert len(md_files) == 6

    for md_file in md_files:
        raw = md_file.read_text(encoding="utf-8")
        chunks = chunk_markdown(md_file.stem, raw, max_chars=400, overlap_chars=50)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert raw[chunk.start_offset : chunk.end_offset] == chunk.text


def test_chunker_handles_no_headings_and_empty_input() -> None:
    plain = "Just a single plain paragraph without any markdown headings."
    chunks = chunk_markdown("doc-plain", plain)
    assert len(chunks) == 1
    assert plain[chunks[0].start_offset : chunks[0].end_offset] == chunks[0].text

    assert chunk_markdown("doc-empty", "   \n\t  ") == []


def test_chunker_validates_arguments() -> None:
    with pytest.raises(ValueError):
        chunk_markdown("", "hello")
    with pytest.raises(ValueError):
        chunk_markdown("doc-1", "hello", max_chars=0)
    with pytest.raises(ValueError):
        chunk_markdown("doc-1", "hello", max_chars=100, overlap_chars=100)
