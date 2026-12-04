"""Technology-independent exceptions for the Memento core."""


class MementoError(Exception):
    """Base exception for Memento domain and coordination errors."""


class DocumentNotFoundError(MementoError):
    """Raised when a requested document does not exist."""


class ChunkNotFoundError(MementoError):
    """Raised when a requested chunk does not exist."""


class ValidationError(MementoError, ValueError):
    """Raised when domain input violates a Memento invariant."""


class StorageError(MementoError):
    """Raised when a storage operation cannot be completed."""


class IndexingError(MementoError):
    """Raised when document indexing fails."""
