"""Deterministic identifiers for Memento domain objects."""

from uuid import NAMESPACE_URL, uuid5


_ID_NAMESPACE = NAMESPACE_URL


def generate_document_id(source_key: str) -> str:
    """Generate a stable document ID from a unique external source key."""
    if not isinstance(source_key, str) or not source_key.strip():
        raise ValueError("source_key must be a non-empty string")
    return f"doc_{uuid5(_ID_NAMESPACE, 'memento:document:' + source_key.strip()).hex}"


def generate_chunk_id(document_id: str, index: int) -> str:
    """Generate a stable chunk ID from its document ID and position."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError("index must be a non-negative integer")
    name = f"memento:chunk:{document_id.strip()}:{index}"
    return f"chk_{uuid5(_ID_NAMESPACE, name).hex}"
