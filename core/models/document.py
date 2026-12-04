"""Technology-independent document domain model."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from .indexing_status import IndexingStatus


@dataclass
class Document:
    """Represents a logical document independently of its storage backend."""

    document_id: str
    title: str
    content: Optional[str] = None
    tags: list[str] = field(default_factory=list)
    version: int = 1
    indexing_status: IndexingStatus = IndexingStatus.PENDING
    hdfs_path: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id must not be empty")
        if not self.title:
            raise ValueError("title must not be empty")
        if self.version < 1:
            raise ValueError("version must be positive")
        if not isinstance(self.indexing_status, IndexingStatus):
            self.indexing_status = IndexingStatus(self.indexing_status)
