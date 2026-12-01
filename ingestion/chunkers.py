import json
import re
from typing import Any, List, Optional, Sequence


# 1. Fixed Chunking
# Splits text into predictable chunks by character count or whitespace-delimited tokens.
def fixed_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 0,
    unit: str = "characters",
) -> List[str]:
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


# 2. Recursive Chunking
# Tries paragraph, line, sentence, word, and character boundaries in that order.
def recursive_chunking(
    text: str,
    chunk_size: int = 500,
    overlap: int = 0,
    separators: Optional[Sequence[str]] = None,
) -> List[str]:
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
    # Add a character overlap between adjacent chunks while preserving the size limit.
    result: List[str] = []
    previous = ""
    for chunk in chunks:
        prefix = previous[-overlap:] if previous else ""
        combined = prefix + chunk
        result.append(combined[:chunk_size].strip())
        previous = chunk
    return [chunk for chunk in result if chunk]


# 3. Semantic Chunking
# Groups adjacent sentences using TF-IDF-like term vectors and cosine similarity.
# This lightweight implementation uses only the Python standard library.
def semantic_chunking(
    text: str,
    chunk_size: int = 500,
    similarity_threshold: float = 0.15,
) -> List[str]:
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


# 4. Markdown Chunking
# Splits Markdown into heading-based sections, retaining headings and content.
def markdown_chunking(text: str, chunk_size: int = 1000) -> List[str]:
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
            chunks.extend(recursive_chunking(section, chunk_size=chunk_size))
    return chunks


# 5. JSON Chunking
# Splits JSON objects/arrays into valid JSON chunks without breaking values.
def json_chunking(data: Any, chunk_size: int = 1000) -> List[str]:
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
            nested_chunks = json_chunking(value, chunk_size)
            for nested in nested_chunks:
                parsed = json.loads(nested)
                wrapped = {key: parsed} if wrapper is dict else [parsed]
                chunks.append(serialize(wrapped))
        else:
            raise ValueError(f"JSON value for key/index {key!r} exceeds chunk_size")
    if current:
        chunks.append(serialize(current))
    return chunks


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Text and structured-data chunking strategies")
    parser.add_argument("strategy", choices=["fixed", "recursive", "semantic", "markdown", "json"])
    parser.add_argument("input", help="Input text, or a path to a JSON file for the json strategy")
    parser.add_argument("--size", type=int, default=500, help="Maximum chunk size")
    parser.add_argument("--overlap", type=int, default=0, help="Overlap for fixed/recursive chunking")
    parser.add_argument("--unit", choices=["characters", "tokens"], default="characters")
    parser.add_argument("--threshold", type=float, default=0.15, help="Semantic similarity threshold")
    args = parser.parse_args()

    if args.strategy == "json":
        with open(args.input, "r", encoding="utf-8") as file:
            source = json.load(file)
        result = json_chunking(source, args.size)
    else:
        with open(args.input, "r", encoding="utf-8") as file:
            source = file.read()
        if args.strategy == "fixed":
            result = fixed_chunking(source, args.size, args.overlap, args.unit)
        elif args.strategy == "recursive":
            result = recursive_chunking(source, args.size, args.overlap)
        elif args.strategy == "semantic":
            result = semantic_chunking(source, args.size, args.threshold)
        else:
            result = markdown_chunking(source, args.size)

    for index, chunk in enumerate(result, 1):
        print(f"--- Chunk {index} ---")
        print(chunk)
