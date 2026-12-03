"""MongoDB document storage adapter."""

import os
from typing import Any, Dict, List, Optional, Sequence

try:
    from pymongo import MongoClient
    from pymongo.collection import Collection
    from pymongo.database import Database
    from pymongo.errors import PyMongoError
except ImportError as exc:  # pragma: no cover
    MongoClient = Any  # type: ignore[assignment,misc]
    Collection = Any  # type: ignore[assignment,misc]
    Database = Any  # type: ignore[assignment,misc]
    PyMongoError = Exception  # type: ignore[assignment,misc]
    _PYMONGO_IMPORT_ERROR: Optional[ImportError] = exc
else:
    _PYMONGO_IMPORT_ERROR = None


def _ensure_pymongo() -> None:
    if _PYMONGO_IMPORT_ERROR is not None:
        raise ImportError("MongoDB support requires pymongo. Install it with: pip install pymongo") from _PYMONGO_IMPORT_ERROR


def create_mongo_client(uri: Optional[str] = None, **kwargs: Any) -> Any:
    """Create a MongoDB client using an explicit URI or MONGODB_URI."""
    _ensure_pymongo()
    connection_uri = uri or os.getenv("MONGODB_URI", "mongodb://localhost:27017")
    return MongoClient(connection_uri, **kwargs)


class MongoStore:
    """Small CRUD wrapper around a MongoDB collection."""

    def __init__(
        self,
        database_name: str,
        collection_name: str,
        client: Optional[Any] = None,
        uri: Optional[str] = None,
        **client_options: Any,
    ) -> None:
        _ensure_pymongo()
        if not database_name or not collection_name:
            raise ValueError("database_name and collection_name must not be empty")
        self.client = client or create_mongo_client(uri, **client_options)
        self.database: Database = self.client[database_name]
        self.collection: Collection = self.database[collection_name]
        self._owns_client = client is None

    def insert_one(self, document: Dict[str, Any]) -> Any:
        if not isinstance(document, dict):
            raise TypeError("document must be a dictionary")
        return self.collection.insert_one(document).inserted_id

    def insert_many(self, documents: Sequence[Dict[str, Any]]) -> List[Any]:
        if not documents:
            return []
        return list(self.collection.insert_many(list(documents)).inserted_ids)

    def find_one(self, query: Optional[Dict[str, Any]] = None, projection: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        return self.collection.find_one(query or {}, projection)

    def find(self, query: Optional[Dict[str, Any]] = None, projection: Optional[Dict[str, Any]] = None, limit: int = 0) -> List[Dict[str, Any]]:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        cursor = self.collection.find(query or {}, projection)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)

    def update_one(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False) -> Any:
        return self.collection.update_one(query, update, upsert=upsert)

    def update_many(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False) -> Any:
        return self.collection.update_many(query, update, upsert=upsert)

    def delete_one(self, query: Dict[str, Any]) -> int:
        return self.collection.delete_one(query).deleted_count

    def delete_many(self, query: Dict[str, Any]) -> int:
        return self.collection.delete_many(query).deleted_count

    def count(self, query: Optional[Dict[str, Any]] = None) -> int:
        return self.collection.count_documents(query or {})

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "MongoStore":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
