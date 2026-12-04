"""Technology-independent document chunk domain model."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass
class Chunk:
    """A stable, independently addressable piece of a document."""

    chunk_id: str
    document_id: str
    content: str
    index: int
    metadata: Mapping[str, Any] = field(default_factory=dict)
    embedding: Optional[tuple[float, ...]] = None

    def __post_init__(self) -> None:
        if not self.chunk_id:
            raise ValueError("chunk_id must not be empty")
        if not self.document_id:
            raise ValueError("document_id must not be empty")
        if self.index < 0:
            raise ValueError("index must be non-negative")
        if self.embedding is not None:
            self.embedding = tuple(float(value) for value in self.embedding)
