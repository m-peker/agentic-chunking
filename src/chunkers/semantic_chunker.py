"""
Semantic Chunking (Context-Aware Chunking)

Divides text based on semantic similarity between consecutive sentences.
When the cosine similarity between sentence embeddings drops below a threshold,
a new chunk boundary is created. This preserves the author's train of thought
much better than rule-based methods.

How it works:
1. Split text into sentences
2. Generate embeddings for each sentence
3. Walk through sentences, tracking cumulative embedding
4. When similarity drops below threshold → new chunk

Best for:
- Dense, unstructured text (academic papers, legal documents, long narratives)
- Content where topic transitions are subtle
- When you want chunks that represent complete ideas

Trade-offs:
+ Preserves semantic boundaries
+ Chunks represent coherent topics
- Requires embedding API calls (cost & latency)
- Threshold tuning is dataset-dependent
"""

import re
import numpy as np
from typing import List, Dict, Any, Optional

from src.chunkers.base_chunker import BaseChunker, Chunk


class SemanticChunker(BaseChunker):
    """
    Splits text at semantic boundaries detected via embedding similarity.

    Args:
        embedding_model: OpenAI embedding model name.
        similarity_threshold: Cosine similarity below which a new chunk starts (0-1).
        min_chunk_size: Minimum characters per chunk (avoid tiny chunks).
        max_chunk_size: Maximum characters before forcing a split.
        buffer_size: Number of sentences to accumulate before checking similarity.
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        similarity_threshold: float = 0.5,
        min_chunk_size: int = 200,
        max_chunk_size: int = 2000,
        buffer_size: int = 1,
    ):
        self.embedding_model = embedding_model
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.buffer_size = buffer_size
        self._embedding_cache: Dict[str, List[float]] = {}

    @property
    def strategy_name(self) -> str:
        return "Semantic Chunking"

    @property
    def strategy_description(self) -> str:
        return (
            f"Splits text at semantic boundaries using {self.embedding_model} "
            f"embeddings. Threshold: {self.similarity_threshold}, "
            f"chunk range: {self.min_chunk_size}-{self.max_chunk_size} chars."
        )

    def chunk(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        md = metadata or {}

        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [Chunk(
                text=text.strip(),
                metadata={**md, "strategy": self.strategy_name},
                chunk_index=0,
            )]

        # Get embeddings for all sentences
        embeddings = self._get_embeddings_batch(sentences)

        # Find breakpoints
        breakpoints = self._find_breakpoints(sentences, embeddings)

        # Build chunks
        chunks = self._build_chunks(sentences, breakpoints, md)

        return chunks

    # ------------------------------------------------------------------
    # Sentence Splitting
    # ------------------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences, handling common abbreviations and edge cases.
        Uses a regex that splits on .!? followed by space and capital letter.
        """
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        # Split on sentence boundaries (.!? followed by space + capital letter or newline)
        # Also split on newlines (which often indicate paragraph/section breaks)
        raw_sentences = re.split(
            r"(?<=[.!?])\s+(?=[A-Z\u00C0-\u00DC])|\n+",
            text
        )

        # Clean and filter
        sentences = []
        for s in raw_sentences:
            s = s.strip()
            if s and len(s) > 5:  # Skip very short fragments
                sentences.append(s)

        return sentences

    # ------------------------------------------------------------------
    # Embedding Generation
    # ------------------------------------------------------------------

    def _get_embeddings_batch(self, sentences: List[str]) -> List[List[float]]:
        """
        Get embeddings for all sentences in a single API call.
        Uses a simple cache to avoid re-embedding identical sentences.
        """
        # Filter out cached sentences
        uncached = []
        uncached_indices = []
        for i, s in enumerate(sentences):
            if s not in self._embedding_cache:
                uncached.append(s)
                uncached_indices.append(i)

        if uncached:
            try:
                from openai import OpenAI
                import os

                client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

                # Batch in groups of 100 (API limit)
                batch_size = 100
                for batch_start in range(0, len(uncached), batch_size):
                    batch = uncached[batch_start:batch_start + batch_size]
                    response = client.embeddings.create(
                        input=batch,
                        model=self.embedding_model,
                    )
                    for j, data in enumerate(response.data):
                        idx = uncached_indices[batch_start + j]
                        self._embedding_cache[sentences[idx]] = data.embedding

            except Exception as e:
                print(f"  ⚠ Embedding API error: {e}. Falling back to dummy embeddings.")
                # Fallback: use random embeddings for demo purposes
                return self._dummy_embeddings(sentences)

        return [self._embedding_cache[s] for s in sentences]

    def _dummy_embeddings(self, sentences: List[str]) -> List[List[float]]:
        """
        Generate dummy embeddings based on character-level features.
        Used as fallback when API is unavailable. NOT for production use.
        """
        np.random.seed(42)
        embeddings = []
        for s in sentences:
            # Simple feature: character bigram hash projected to 256 dimensions
            vec = np.zeros(256)
            for i in range(len(s) - 1):
                bigram = s[i:i + 2]
                idx = hash(bigram) % 256
                vec[idx] += 1
            # Normalize
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            embeddings.append(vec.tolist())
        return embeddings

    # ------------------------------------------------------------------
    # Breakpoint Detection
    # ------------------------------------------------------------------

    def _find_breakpoints(
        self,
        sentences: List[str],
        embeddings: List[List[float]],
    ) -> List[int]:
        """
        Walk through sentences and identify where semantic breaks occur.
        Returns indices of the LAST sentence in each chunk.
        """
        breakpoints = []
        current_start = 0
        current_embedding = np.array(embeddings[0])

        for i in range(1, len(sentences)):
            current_text = " ".join(sentences[current_start:i + 1])
            next_embedding = np.array(embeddings[i])

            # Cosine similarity with current chunk's mean embedding
            similarity = self._cosine_similarity(current_embedding, next_embedding)

            # Check if we should break
            should_break = similarity < self.similarity_threshold

            # Also break if we exceed max_chunk_size
            if len(current_text) >= self.max_chunk_size:
                should_break = True

            if should_break and len(" ".join(sentences[current_start:i])) >= self.min_chunk_size:
                breakpoints.append(i - 1)
                current_start = i
                current_embedding = next_embedding
            else:
                # Update running mean embedding
                n = i - current_start + 1
                current_embedding = (current_embedding * (n - 1) + next_embedding) / n

        # The last chunk always ends at the last sentence
        if current_start < len(sentences) - 1:
            breakpoints.append(len(sentences) - 1)
        elif not breakpoints:
            breakpoints.append(len(sentences) - 1)

        return breakpoints

    def _cosine_similarity(
        self, a: np.ndarray, b: np.ndarray
    ) -> float:
        """Compute cosine similarity between two vectors."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))

    # ------------------------------------------------------------------
    # Chunk Building
    # ------------------------------------------------------------------

    def _build_chunks(
        self,
        sentences: List[str],
        breakpoints: List[int],
        metadata: Dict[str, Any],
    ) -> List[Chunk]:
        """Build final chunks from sentences and breakpoints."""
        chunks = []
        start = 0

        for bp in breakpoints:
            chunk_sentences = sentences[start:bp + 1]
            chunk_text = " ".join(chunk_sentences).strip()

            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    metadata={
                        **metadata,
                        "strategy": self.strategy_name,
                        "sentence_count": len(chunk_sentences),
                        "char_count": len(chunk_text),
                    },
                    chunk_index=len(chunks),
                ))

            start = bp + 1

        return chunks
