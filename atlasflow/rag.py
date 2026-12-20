import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from atlasflow.config import get_settings


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str
    tokens: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedChunk:
    source: str
    text: str
    score: float


class LocalTravelRetriever:
    """Small, dependency-free BM25 retriever for curated Markdown guidance."""

    def __init__(self, knowledge_dir: Path):
        self.chunks = self._load_chunks(knowledge_dir)
        if not self.chunks:
            raise RuntimeError(f"No RAG documents found in {knowledge_dir}")

        self.average_length = sum(len(chunk.tokens) for chunk in self.chunks) / len(
            self.chunks
        )
        self.document_frequency = Counter()
        for chunk in self.chunks:
            self.document_frequency.update(set(chunk.tokens))

    @staticmethod
    def _load_chunks(knowledge_dir: Path) -> list[Chunk]:
        chunks: list[Chunk] = []
        for path in sorted(knowledge_dir.glob("*.md")):
            paragraphs = [
                paragraph.strip()
                for paragraph in re.split(r"\n\s*\n", path.read_text(encoding="utf-8"))
                if paragraph.strip()
            ]
            buffer: list[str] = []
            word_count = 0
            index = 0
            for paragraph in paragraphs:
                paragraph_words = len(paragraph.split())
                if buffer and word_count + paragraph_words > 150:
                    text = "\n\n".join(buffer)
                    chunks.append(
                        Chunk(path.name, index, text, tuple(_tokens(text)))
                    )
                    index += 1
                    buffer = buffer[-1:]
                    word_count = len(buffer[0].split()) if buffer else 0
                buffer.append(paragraph)
                word_count += paragraph_words
            if buffer:
                text = "\n\n".join(buffer)
                chunks.append(Chunk(path.name, index, text, tuple(_tokens(text))))
        return chunks

    def search(self, query: str, limit: int = 4) -> list[RetrievedChunk]:
        query_terms = Counter(_tokens(query))
        if not query_terms:
            return []

        total = len(self.chunks)
        k1, b = 1.5, 0.75
        ranked: list[RetrievedChunk] = []
        for chunk in self.chunks:
            frequencies = Counter(chunk.tokens)
            score = 0.0
            for term, query_frequency in query_terms.items():
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                document_frequency = self.document_frequency.get(term, 0)
                inverse_document_frequency = math.log(
                    1 + (total - document_frequency + 0.5) / (document_frequency + 0.5)
                )
                denominator = frequency + k1 * (
                    1 - b + b * len(chunk.tokens) / self.average_length
                )
                score += (
                    inverse_document_frequency
                    * (frequency * (k1 + 1) / denominator)
                    * query_frequency
                )
            if score > 0:
                ranked.append(RetrievedChunk(chunk.source, chunk.text, score))

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:limit]


@lru_cache(maxsize=1)
def get_retriever() -> LocalTravelRetriever:
    return LocalTravelRetriever(get_settings().project_root / "knowledge")


def retrieve_context(query: str, limit: int = 4) -> str:
    from atlasflow.telemetry import log
    matches = get_retriever().search(query, limit=limit)
    log("RAG retrieval", hits=len(matches), sources=[hit.source for hit in matches])
    if not matches:
        return "No local knowledge chunks matched this request."

    sections = []
    for match in matches:
        sections.append(
            f"[Source: {match.source} | relevance: {match.score:.2f}]\n{match.text}"
        )
    return "\n\n---\n\n".join(sections)

