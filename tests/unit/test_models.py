import pytest

from core.models import Chunk, Document, IndexingStatus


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
