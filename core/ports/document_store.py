"""Technology-neutral contract for document metadata storage."""

from abc import ABC, abstractmethod
from typing import Optional, Sequence

from core.models.document import Document


class DocumentStore(ABC):
    """Port implemented by document storage adapters."""

    @abstractmethod
    def save(self, document: Document) -> None:
        """Create or update a document."""
        raise NotImplementedError

    @abstractmethod
    def get(self, document_id: str) -> Optional[Document]:
        """Return a document by its stable ID, or None."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, document_id: str) -> bool:
        """Delete a document and report whether it existed."""
        raise NotImplementedError

    @abstractmethod
    def list_by_tags(self, tags: Sequence[str], limit: int = 100) -> list[Document]:
        """List documents matching all requested tags."""
        raise NotImplementedError

    @abstractmethod
    def update_indexing_status(self, document_id: str, status: str) -> None:
        """Update the indexing lifecycle state of a document."""
        raise NotImplementedError
