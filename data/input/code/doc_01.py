"""
RAG Pipeline with Configurable Chunking
========================================
A modular Retrieval-Augmented Generation pipeline demonstrating
how different chunking strategies affect retrieval quality.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Dict, Any
from enum import Enum
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy Pattern for Chunking
# ---------------------------------------------------------------------------

class ChunkingStrategy(Enum):
    """Available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    DOCUMENT_BASED = "document_based"
    SEMANTIC = "semantic"
    LLM_BASED = "llm_based"


class ChunkerProtocol(Protocol):
    """Protocol that all chunkers must implement."""

    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Split text into chunks with metadata."""
        ...

    @property
    def strategy_name(self) -> str:
        """Human-readable strategy name."""
        ...


@dataclass
class Chunk:
    """A single chunk produced by any chunking strategy."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    token_count: int = 0

    def __post_init__(self):
        if not self.token_count:
            from src.utils.helpers import count_tokens
            self.token_count = count_tokens(self.text)


class FixedSizeChunker:
    """Splits text into fixed-size chunks with overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy_name = "Fixed-Size Chunking"

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        words = text.split()
        chunks = []
        step = self.chunk_size - self.overlap

        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            if not chunk_words:
                continue
            chunk_text = " ".join(chunk_words)
            chunks.append(Chunk(
                text=chunk_text,
                metadata={**(metadata or {}), "strategy": self.strategy_name},
                chunk_index=len(chunks)
            ))

        logger.info(f"FixedSizeChunker: {len(chunks)} chunks from {len(words)} words")
        return chunks


class RecursiveChunker:
    """Recursively splits text using prioritized separators."""

    SEPARATORS = ["\n\n", "\n", ". ", " "]

    def __init__(self, max_chunk_size: int = 1000):
        self.max_chunk_size = max_chunk_size
        self.strategy_name = "Recursive Chunking"

    def _recursive_split(self, text: str, depth: int = 0) -> List[str]:
        if len(text) <= self.max_chunk_size or depth >= len(self.SEPARATORS):
            return [text.strip()] if text.strip() else []

        separator = self.SEPARATORS[depth]
        if separator not in text:
            return self._recursive_split(text, depth + 1)

        parts = text.split(separator)
        result = []
        buffer = ""

        for part in parts:
            candidate = buffer + separator + part if buffer else part
            if len(candidate) <= self.max_chunk_size:
                buffer = candidate
            else:
                if buffer:
                    result.append(buffer.strip())
                buffer = part

        if buffer:
            result.append(buffer.strip())

        # Recurse on oversized chunks
        final = []
        for chunk in result:
            if len(chunk) > self.max_chunk_size:
                final.extend(self._recursive_split(chunk, depth + 1))
            else:
                final.append(chunk)

        return final

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        raw_chunks = self._recursive_split(text)
        return [
            Chunk(
                text=c,
                metadata={**(metadata or {}), "strategy": self.strategy_name},
                chunk_index=i
            )
            for i, c in enumerate(raw_chunks) if c
        ]


class SemanticChunker:
    """Chunks based on semantic similarity drop between sentences."""

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 100
    ):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.strategy_name = "Semantic Chunking"

    def _get_embeddings(self, sentences: List[str]) -> List[List[float]]:
        """Get embeddings for a list of sentences."""
        import numpy as np
        from openai import OpenAI

        client = OpenAI()
        response = client.embeddings.create(
            input=sentences,
            model=self.embedding_model
        )
        return [d.embedding for d in response.data]

    def chunk(self, text: str, metadata: Optional[Dict] = None) -> List[Chunk]:
        import numpy as np
        import re

        # Split into sentences
        sentences = re.split(r"(?<=[.!?])\s+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) <= 1:
            return [Chunk(text=text, metadata=metadata or {}, chunk_index=0)]

        embeddings = self._get_embeddings(sentences)

        # Find semantic breakpoints
        chunks = []
        current_chunk = [sentences[0]]
        current_embedding = embeddings[0]

        for i in range(1, len(sentences)):
            similarity = np.dot(current_embedding, embeddings[i]) / (
                np.linalg.norm(current_embedding) * np.linalg.norm(embeddings[i])
            )

            if similarity < self.similarity_threshold and len(" ".join(current_chunk)) >= self.min_chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentences[i]]
                current_embedding = embeddings[i]
            else:
                current_chunk.append(sentences[i])
                # Update running average embedding
                current_embedding = np.mean([current_embedding, embeddings[i]], axis=0)

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return [
            Chunk(
                text=c,
                metadata={**(metadata or {}), "strategy": self.strategy_name},
                chunk_index=i
            )
            for i, c in enumerate(chunks)
        ]


# ---------------------------------------------------------------------------
# RAG Pipeline
# ---------------------------------------------------------------------------

@dataclass
class RAGPipeline:
    """End-to-end RAG pipeline with configurable chunking."""
    chunker: ChunkerProtocol
    embedding_model: str = "text-embedding-3-small"
    top_k: int = 5

    def ingest(self, documents: List[str]) -> List[Chunk]:
        """Ingest documents: chunk and embed."""
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk(doc, metadata={"source": "document"})
            all_chunks.extend(chunks)
        logger.info(f"Ingested {len(documents)} docs → {len(all_chunks)} chunks")
        return all_chunks

    def retrieve(self, query: str, chunks: List[Chunk]) -> List[Chunk]:
        """Retrieve top-K chunks for a query (simplified — no vector store)."""
        # In production, this would use a vector database
        return chunks[:self.top_k]

    def generate(self, query: str, context_chunks: List[Chunk]) -> str:
        """Generate an answer given retrieved context."""
        context = "\n\n".join(c.text for c in context_chunks)
        # In production, this would call an LLM
        return f"Answer based on {len(context_chunks)} chunks of context."


# ---------------------------------------------------------------------------
# Usage Example
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    sample_text = "This is a sample document. " * 100

    # Try different strategies
    for chunker in [
        FixedSizeChunker(chunk_size=200),
        RecursiveChunker(max_chunk_size=500),
    ]:
        pipeline = RAGPipeline(chunker=chunker)
        chunks = pipeline.ingest([sample_text])
        print(f"{chunker.strategy_name}: {len(chunks)} chunks")
