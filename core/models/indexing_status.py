"""Technology-independent document indexing lifecycle."""

from enum import Enum


class IndexingStatus(str, Enum):
    """Possible states of a document's indexing lifecycle."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    INDEXED = "INDEXED"
    FAILED = "FAILED"
