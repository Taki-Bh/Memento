"""Technology-neutral contract for vector storage and similarity search."""

from abc import ABC, abstractmethod
from typing import Any, Mapping, Optional, Sequence

from core.models.chunk import Chunk


class VectorStore(ABC):
    """Port implemented by vector database adapters."""

    @abstractmethod
    def upsert(self, chunks: Sequence[Chunk]) -> None:
        """Insert or update chunks and their embeddings."""
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        embedding: Sequence[float],
        limit: int = 10,
        filters: Optional[Mapping[str, Any]] = None,
    ) -> list[Chunk]:
        """Return the nearest chunks matching technology-neutral filters."""
        raise NotImplementedError

    @abstractmethod
    def get(self, chunk_ids: Sequence[str]) -> list[Chunk]:
        """Retrieve chunks by stable IDs."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, chunk_ids: Sequence[str]) -> int:
        """Delete chunks and return the number of deleted items."""
        raise NotImplementedError
