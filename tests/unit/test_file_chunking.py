from pathlib import Path

import pytest

from ingestion.chunkers import (
    fixed_chunking,
    markdown_chunking,
    recursive_chunking,
    semantic_chunking,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILE = PROJECT_ROOT / "file.txt"


@pytest.fixture(scope="module")
def source_text():
    """Load the test document without displaying or exposing its contents."""
    assert SOURCE_FILE.is_file(), f"Input file not found: {SOURCE_FILE}"
    text = SOURCE_FILE.read_text(encoding="utf-8")
    assert text.strip(), "Input file must not be empty"
    return text


def test_fixed_chunking_on_file(source_text):
    chunks = fixed_chunking(source_text, chunk_size=500, overlap=0)

    assert chunks
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert "".join(chunks) == source_text


def test_recursive_chunking_on_file(source_text):
    chunks = recursive_chunking(source_text, chunk_size=500, overlap=0)

    assert chunks
    assert all(chunk.strip() for chunk in chunks)
    assert all(len(chunk) <= 500 for chunk in chunks)


def test_semantic_chunking_on_file(source_text):
    chunks = semantic_chunking(
        source_text,
        chunk_size=1000,
        similarity_threshold=0.15,
    )

    assert chunks
    assert all(chunk.strip() for chunk in chunks)


def test_markdown_chunking_on_file(source_text):
    chunks = markdown_chunking(source_text, chunk_size=1000)

    assert chunks
    assert all(chunk.strip() for chunk in chunks)


def test_chunkers_handle_empty_input():
    assert fixed_chunking("") == []
    assert recursive_chunking("") == []
    assert semantic_chunking("") == []
    assert markdown_chunking("") == []


def test_fixed_chunking_rejects_invalid_size():
    with pytest.raises(ValueError):
        fixed_chunking("example", chunk_size=0)
