"""Qdrant vector storage adapter."""

import os
from typing import Any, Dict, List, Optional, Sequence, Union

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams
except ImportError as exc:  # pragma: no cover
    QdrantClient = Any  # type: ignore[assignment,misc]
    Distance = Any  # type: ignore[assignment,misc]
    PointIdsList = Any  # type: ignore[assignment,misc]
    PointStruct = Any  # type: ignore[assignment,misc]
    VectorParams = Any  # type: ignore[assignment,misc]
    _QDRANT_IMPORT_ERROR: Optional[ImportError] = exc
else:
    _QDRANT_IMPORT_ERROR = None

PointId = Union[int, str]
_DISTANCE_MAP: Dict[str, Any] = {}
if _QDRANT_IMPORT_ERROR is None:
    _DISTANCE_MAP = {
        "cosine": Distance.COSINE,
        "euclid": Distance.EUCLID,
        "dot": Distance.DOT,
        "manhattan": Distance.MANHATTAN,
    }


def _ensure_qdrant() -> None:
    if _QDRANT_IMPORT_ERROR is not None:
        raise ImportError("Qdrant support requires qdrant-client. Install it with: pip install qdrant-client") from _QDRANT_IMPORT_ERROR


def create_qdrant_client(url: Optional[str] = None, api_key: Optional[str] = None, **kwargs: Any) -> Any:
    """Create a Qdrant client using explicit settings or environment variables."""
    _ensure_qdrant()
    endpoint = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    key = api_key or os.getenv("QDRANT_API_KEY")
    if key:
        kwargs["api_key"] = key
    return QdrantClient(url=endpoint, **kwargs)


class QdrantStore:
    """Manage vectors in a single Qdrant collection."""

    def __init__(
        self,
        collection_name: str,
        vector_size: Optional[int] = None,
        distance: str = "cosine",
        client: Optional[Any] = None,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        create_if_missing: bool = True,
        **client_options: Any,
    ) -> None:
        _ensure_qdrant()
        if not collection_name:
            raise ValueError("collection_name must not be empty")
        if distance.lower() not in _DISTANCE_MAP:
            raise ValueError(f"Unsupported distance {distance!r}; choose from {', '.join(_DISTANCE_MAP)}")
        if vector_size is not None and vector_size <= 0:
            raise ValueError("vector_size must be positive")
        self.client = client or create_qdrant_client(url, api_key, **client_options)
        self.collection_name = collection_name
        self._owns_client = client is None
        if create_if_missing:
            self.ensure_collection(vector_size, distance)

    def ensure_collection(self, vector_size: Optional[int] = None, distance: str = "cosine") -> None:
        if self.client.collection_exists(self.collection_name):
            return
        if vector_size is None or vector_size <= 0:
            raise ValueError("A positive vector_size is required to create a collection")
        if distance.lower() not in _DISTANCE_MAP:
            raise ValueError(f"Unsupported distance: {distance}")
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=vector_size, distance=_DISTANCE_MAP[distance.lower()]),
        )

    def upsert(self, ids: Sequence[PointId], vectors: Sequence[Sequence[float]], payloads: Optional[Sequence[Dict[str, Any]]] = None, wait: bool = True) -> Any:
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if payloads is not None and len(payloads) != len(ids):
            raise ValueError("payloads and ids must have the same length")
        points = [
            PointStruct(id=point_id, vector=list(vector), payload=payloads[index] if payloads is not None else None)
            for index, (point_id, vector) in enumerate(zip(ids, vectors))
        ]
        if not points:
            return None
        return self.client.upsert(collection_name=self.collection_name, points=points, wait=wait)

    def search(self, vector: Sequence[float], limit: int = 10, query_filter: Any = None, with_payload: bool = True, with_vectors: bool = False, score_threshold: Optional[float] = None) -> List[Any]:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if hasattr(self.client, "query_points"):
            response = self.client.query_points(
                collection_name=self.collection_name,
                query=list(vector),
                query_filter=query_filter,
                limit=limit,
                with_payload=with_payload,
                with_vectors=with_vectors,
                score_threshold=score_threshold,
            )
            return response.points
        return self.client.search(
            collection_name=self.collection_name,
            query_vector=list(vector),
            query_filter=query_filter,
            limit=limit,
            with_payload=with_payload,
            with_vectors=with_vectors,
            score_threshold=score_threshold,
        )

    def retrieve(self, ids: Sequence[PointId], with_payload: bool = True, with_vectors: bool = False) -> List[Any]:
        if not ids:
            return []
        return self.client.retrieve(
            collection_name=self.collection_name,
            ids=list(ids),
            with_payload=with_payload,
            with_vectors=with_vectors,
        )

    def delete(self, ids: Sequence[PointId], wait: bool = True) -> Any:
        if not ids:
            return None
        return self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointIdsList(points=list(ids)),
            wait=wait,
        )

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "QdrantStore":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
