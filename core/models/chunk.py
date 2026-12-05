"""Technology-independent document chunk domain model and chunking strategies."""

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence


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

    @staticmethod
    def fixed_chunking(
        text: str,
        chunk_size: int = 500,
        overlap: int = 0,
        unit: str = "characters",
    ) -> List[str]:
        """Split text into predictable character- or token-based chunks."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        if unit == "characters":
            step = chunk_size - overlap
            return [text[i:i + chunk_size] for i in range(0, len(text), step)]
        if unit == "tokens":
            tokens = text.split()
            step = chunk_size - overlap
            return [" ".join(tokens[i:i + chunk_size]) for i in range(0, len(tokens), step)]
        raise ValueError("unit must be 'characters' or 'tokens'")

    @staticmethod
    def recursive_chunking(
        text: str,
        chunk_size: int = 500,
        overlap: int = 0,
        separators: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Split text recursively using paragraph, line, sentence, and word boundaries."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        separators = list(separators) if separators is not None else ["\n\n", "\n", ". ", " ", ""]

        def split_recursive(value: str, remaining: Sequence[str]) -> List[str]:
            if len(value) <= chunk_size:
                return [value] if value else []
            if not remaining:
                return [value[i:i + chunk_size] for i in range(0, len(value), chunk_size)]
            separator = remaining[0]
            if separator and separator in value:
                pieces = value.split(separator)
                units = [piece + separator for piece in pieces[:-1]] + ([pieces[-1]] if pieces[-1] else [])
            elif separator == "":
                units = list(value)
            else:
                return split_recursive(value, remaining[1:])

            chunks: List[str] = []
            current = ""
            for unit in units:
                if len(unit) > chunk_size:
                    if current:
                        chunks.append(current)
                        current = ""
                    chunks.extend(split_recursive(unit, remaining[1:]))
                elif len(current) + len(unit) <= chunk_size:
                    current += unit
                else:
                    if current:
                        chunks.append(current)
                    current = unit
            if current:
                chunks.append(current)
            return chunks

        chunks = split_recursive(text, separators)
        if overlap == 0 or len(chunks) < 2:
            return [chunk.strip() for chunk in chunks if chunk.strip()]

        result: List[str] = []
        previous = ""
        for chunk in chunks:
            prefix = previous[-overlap:] if previous else ""
            combined = prefix + chunk
            result.append(combined[:chunk_size].strip())
            previous = chunk
        return [chunk for chunk in result if chunk]

    @staticmethod
    def semantic_chunking(
        text: str,
        chunk_size: int = 500,
        similarity_threshold: float = 0.15,
    ) -> List[str]:
        """Group adjacent sentences using term-frequency cosine similarity."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1")
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        sentences = [sentence.strip() for sentence in sentences if sentence.strip()]
        if not sentences:
            return []

        def vector(sentence: str) -> dict:
            words = re.findall(r"\b\w+\b", sentence.lower())
            counts = {}
            for word in words:
                counts[word] = counts.get(word, 0) + 1
            return counts

        def cosine(a: dict, b: dict) -> float:
            dot = sum(value * b.get(word, 0) for word, value in a.items())
            norm_a = sum(value * value for value in a.values()) ** 0.5
            norm_b = sum(value * value for value in b.values()) ** 0.5
            return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0

        chunks: List[str] = []
        current = sentences[0]
        current_vector = vector(current)
        for sentence in sentences[1:]:
            sentence_vector = vector(sentence)
            similarity = cosine(current_vector, sentence_vector)
            if len(current) + len(sentence) + 1 <= chunk_size and similarity >= similarity_threshold:
                current += " " + sentence
                for word, count in sentence_vector.items():
                    current_vector[word] = current_vector.get(word, 0) + count
            else:
                chunks.append(current)
                current = sentence
                current_vector = sentence_vector
            if len(current) > chunk_size:
                chunks.append(current[:chunk_size])
                current = current[chunk_size:].strip()
                current_vector = vector(current)
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def markdown_chunking(text: str, chunk_size: int = 1000) -> List[str]:
        """Split Markdown into heading-based sections while retaining headings."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        lines = text.splitlines()
        sections: List[str] = []
        current: List[str] = []
        in_fence = False
        for line in lines:
            if line.strip().startswith("```") or line.strip().startswith("~~~"):
                in_fence = not in_fence
            is_heading = not in_fence and bool(re.match(r"^#{1,6}\s+", line))
            if is_heading and current:
                sections.append("\n".join(current).strip())
                current = []
            current.append(line)
        if current:
            sections.append("\n".join(current).strip())

        chunks: List[str] = []
        for section in sections:
            if len(section) <= chunk_size:
                if section:
                    chunks.append(section)
            else:
                chunks.extend(Chunk.recursive_chunking(section, chunk_size=chunk_size))
        return chunks

    @staticmethod
    def json_chunking(data: Any, chunk_size: int = 1000) -> List[str]:
        """Split JSON objects and arrays into valid JSON chunks without breaking values."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON input: {exc}") from exc

        def serialize(value: Any) -> str:
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

        if len(serialize(data)) <= chunk_size:
            return [serialize(data)]

        if isinstance(data, dict):
            entries = list(data.items())
            wrapper = dict
        elif isinstance(data, list):
            entries = list(enumerate(data))
            wrapper = list
        else:
            raise ValueError("A JSON scalar exceeds chunk_size and cannot be split structurally")

        chunks: List[str] = []
        current = {} if wrapper is dict else []
        for key, value in entries:
            candidate = dict(current) if wrapper is dict else list(current)
            if wrapper is dict:
                candidate[key] = value
            else:
                candidate.append(value)
            if len(serialize(candidate)) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(serialize(current))
                current = {} if wrapper is dict else []
            single = {key: value} if wrapper is dict else [value]
            if len(serialize(single)) <= chunk_size:
                current = single
            elif isinstance(value, (dict, list)):
                nested_chunks = Chunk.json_chunking(value, chunk_size)
                for nested in nested_chunks:
                    parsed = json.loads(nested)
                    wrapped = {key: parsed} if wrapper is dict else [parsed]
                    chunks.append(serialize(wrapped))
            else:
                raise ValueError(f"JSON value for key/index {key!r} exceeds chunk_size")
        if current:
            chunks.append(serialize(current))
        return chunks
