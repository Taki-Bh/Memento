import json

import pytest

from core.models import Chunk, Document, IndexingStatus


# Document model tests

def test_document_defaults():
    document = Document(document_id="doc_1", title="Example")
    assert document.version == 1
    assert document.indexing_status is IndexingStatus.PENDING
    assert document.tags == []
    assert document.metadata == {}


def test_document_rejects_empty_id():
    with pytest.raises(ValueError):
        Document(document_id="", title="Example")


def test_document_rejects_empty_title():
    with pytest.raises(ValueError):
        Document(document_id="doc_1", title="")


def test_document_rejects_invalid_version():
    with pytest.raises(ValueError):
        Document(document_id="doc_1", title="Example", version=0)


def test_document_converts_status_string():
    document = Document(document_id="doc_1", title="Example", indexing_status="INDEXED")
    assert document.indexing_status is IndexingStatus.INDEXED


def test_document_mutable_defaults_are_independent():
    first = Document(document_id="doc_1", title="First")
    second = Document(document_id="doc_2", title="Second")
    first.tags.append("tag")
    assert second.tags == []


# Chunk model tests

def test_chunk_defaults_and_embedding_conversion():
    chunk = Chunk(
        chunk_id="chunk_1",
        document_id="doc_1",
        content="hello",
        index=0,
        embedding=[1, 2.5],
    )
    assert chunk.embedding == (1.0, 2.5)
    assert chunk.metadata == {}


def test_chunk_rejects_empty_ids():
    with pytest.raises(ValueError):
        Chunk(chunk_id="", document_id="doc_1", content="hello", index=0)
    with pytest.raises(ValueError):
        Chunk(chunk_id="chunk_1", document_id="", content="hello", index=0)


def test_chunk_rejects_negative_index():
    with pytest.raises(ValueError):
        Chunk(chunk_id="chunk_1", document_id="doc_1", content="hello", index=-1)


# Fixed chunking tests

class TestFixedChunking:
    def test_splits_text_by_characters(self):
        assert Chunk.fixed_chunking("abcdefgh", chunk_size=3) == ["abc", "def", "gh"]

    def test_splits_text_by_tokens(self):
        assert Chunk.fixed_chunking("one two three four", chunk_size=2, unit="tokens") == [
            "one two", "three four"
        ]

    def test_applies_character_overlap(self):
        assert Chunk.fixed_chunking("abcdef", chunk_size=4, overlap=2) == ["abcd", "cdef", "ef"]

    def test_applies_token_overlap(self):
        assert Chunk.fixed_chunking(
            "one two three four", chunk_size=3, overlap=1, unit="tokens"
        ) == ["one two three", "three four"]

    def test_handles_empty_text(self):
        assert Chunk.fixed_chunking("") == []

    def test_rejects_invalid_size_and_overlap(self):
        with pytest.raises(ValueError):
            Chunk.fixed_chunking("hello", chunk_size=0)
        with pytest.raises(ValueError):
            Chunk.fixed_chunking("hello", chunk_size=3, overlap=-1)
        with pytest.raises(ValueError):
            Chunk.fixed_chunking("hello", chunk_size=3, overlap=3)

    def test_rejects_unknown_unit(self):
        with pytest.raises(ValueError, match="unit"):
            Chunk.fixed_chunking("hello", unit="words")


# Recursive chunking tests

class TestRecursiveChunking:
    def test_splits_at_paragraph_boundaries(self):
        text = "First paragraph.\n\nSecond paragraph."
        chunks = Chunk.recursive_chunking(text, chunk_size=20)
        assert chunks == ["First paragraph.", "Second paragraph."]

    def test_splits_long_text_within_size_limit(self):
        chunks = Chunk.recursive_chunking("abcdefghij", chunk_size=4)
        assert chunks == ["abcd", "efgh", "ij"]
        assert all(len(chunk) <= 4 for chunk in chunks)

    def test_applies_overlap_between_chunks(self):
        chunks = Chunk.recursive_chunking("abcdefgh", chunk_size=4, overlap=2)
        assert chunks == ["abcd", "cdef"]

    def test_strips_empty_chunks(self):
        assert Chunk.recursive_chunking("   ", chunk_size=5) == []

    def test_accepts_custom_separators(self):
        chunks = Chunk.recursive_chunking(
            "alpha|beta|gamma", chunk_size=7, separators=["|", ""]
        )
        assert chunks == ["alpha|", "beta|", "gamma"]

    def test_rejects_invalid_size_and_overlap(self):
        with pytest.raises(ValueError):
            Chunk.recursive_chunking("hello", chunk_size=0)
        with pytest.raises(ValueError):
            Chunk.recursive_chunking("hello", chunk_size=4, overlap=-1)
        with pytest.raises(ValueError):
            Chunk.recursive_chunking("hello", chunk_size=4, overlap=4)


# Semantic chunking tests

class TestSemanticChunking:
    def test_groups_similar_adjacent_sentences(self):
        text = "Cats like milk. Cats drink milk. Dogs enjoy walks."
        chunks = Chunk.semantic_chunking(text, chunk_size=100, similarity_threshold=0.2)
        assert chunks == ["Cats like milk. Cats drink milk.", "Dogs enjoy walks."]

    def test_separates_sentences_when_threshold_is_high(self):
        text = "Cats like milk. Dogs enjoy walks."
        chunks = Chunk.semantic_chunking(text, similarity_threshold=1.0)
        assert chunks == ["Cats like milk.", "Dogs enjoy walks."]

    def test_respects_chunk_size(self):
        text = "First sentence. Second sentence. Third sentence."
        chunks = Chunk.semantic_chunking(text, chunk_size=20)
        assert all(len(chunk) <= 20 for chunk in chunks)

    def test_handles_empty_text(self):
        assert Chunk.semantic_chunking("   ") == []

    def test_rejects_invalid_size_and_threshold(self):
        with pytest.raises(ValueError):
            Chunk.semantic_chunking("hello", chunk_size=0)
        with pytest.raises(ValueError):
            Chunk.semantic_chunking("hello", similarity_threshold=-1.1)
        with pytest.raises(ValueError):
            Chunk.semantic_chunking("hello", similarity_threshold=1.1)


# Markdown chunking tests

class TestMarkdownChunking:
    def test_splits_by_headings_and_retains_headings(self):
        text = "# Introduction\nFirst section.\n\n## Details\nMore details."
        chunks = Chunk.markdown_chunking(text)
        assert chunks == ["# Introduction\nFirst section.", "## Details\nMore details."]

    def test_preserves_headings_inside_code_fences(self):
        text = "# Example\n```python\n# This is code\nprint('hello')\n```\n# Next\nContent"
        chunks = Chunk.markdown_chunking(text)
        assert len(chunks) == 2
        assert "# This is code" in chunks[0]
        assert chunks[1] == "# Next\nContent"

    def test_splits_oversized_sections(self):
        text = "# Heading\n" + "word " * 20
        chunks = Chunk.markdown_chunking(text, chunk_size=20)
        assert len(chunks) > 1
        assert all(len(chunk) <= 20 for chunk in chunks)

    def test_handles_empty_markdown(self):
        assert Chunk.markdown_chunking("") == []

    def test_rejects_non_positive_chunk_size(self):
        with pytest.raises(ValueError):
            Chunk.markdown_chunking("# Heading", chunk_size=0)


# JSON chunking tests

class TestJsonChunking:
    def test_serializes_small_object(self):
        assert Chunk.json_chunking({"name": "Alice", "age": 30}) == [
            '{"name":"Alice","age":30}'
        ]

    def test_splits_large_object_into_valid_json_chunks(self):
        data = {"a": "one", "b": "two", "c": "three"}
        chunks = Chunk.json_chunking(data, chunk_size=13)
        parsed = [json.loads(chunk) for chunk in chunks]
        assert all(len(chunk) <= 13 for chunk in chunks)
        assert {key: value for part in parsed for key, value in part.items()} == data

    def test_splits_large_array_into_valid_json_chunks(self):
        data = ["alpha", "bravo", "charlie", "delta"]
        chunks = Chunk.json_chunking(data, chunk_size=13)
        parsed = [json.loads(chunk) for chunk in chunks]
        assert all(isinstance(part, list) for part in parsed)
        assert all(len(chunk) <= 13 for chunk in chunks)
        assert [item for part in parsed for item in part] == data

    def test_accepts_json_string_input(self):
        assert Chunk.json_chunking('{"hello":"world"}') == ['{"hello":"world"}']

    def test_preserves_unicode(self):
        chunks = Chunk.json_chunking({"greeting": "こんにちは"})
        assert json.loads(chunks[0]) == {"greeting": "こんにちは"}

    def test_rejects_invalid_json_string(self):
        with pytest.raises(ValueError, match="Invalid JSON input"):
            Chunk.json_chunking("{invalid json}")

    def test_rejects_oversized_scalar(self):
        with pytest.raises(ValueError, match="scalar"):
            Chunk.json_chunking(json.dumps("a very long scalar"), chunk_size=5)

    def test_rejects_oversized_string_value(self):
        with pytest.raises(ValueError, match="exceeds chunk_size"):
            Chunk.json_chunking({"key": "a very long value"}, chunk_size=8)

    def test_rejects_non_positive_chunk_size(self):
        with pytest.raises(ValueError):
            Chunk.json_chunking({"hello": "world"}, chunk_size=0)
