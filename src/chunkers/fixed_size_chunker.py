"""
Fixed-Size Chunking (Token Chunking)

The simplest chunking strategy: splits text into chunks of a predetermined
size (measured in tokens or words) with optional overlap between chunks.

Best for:
- Quick prototyping and baseline measurements
- Documents without consistent structure
- When speed is the top priority

Trade-offs:
+ Fast, simple, predictable
- Ignores semantic boundaries
- Can split mid-sentence or mid-word
"""

import re
from typing import List, Dict, Any, Optional

from src.chunkers.base_chunker import BaseChunker, Chunk


class FixedSizeChunker(BaseChunker):
    """
    Splits text into fixed-size chunks with configurable overlap.

    Args:
        chunk_size: Target size of each chunk in tokens (default: 512).
        overlap: Number of tokens to overlap between consecutive chunks (default: 50).
        use_word_boundaries: If True, split on word boundaries. If False, split on characters.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap: int = 50,
        use_word_boundaries: bool = True,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.use_word_boundaries = use_word_boundaries

    @property
    def strategy_name(self) -> str:
        return "Fixed-Size Chunking"

    @property
    def strategy_description(self) -> str:
        return (
            f"Splits text into chunks of ~{self.chunk_size} tokens "
            f"with {self.overlap}-token overlap. "
            f"{'Respects word boundaries.' if self.use_word_boundaries else 'Splits by character count.'}"
        )

    def chunk(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        md = metadata or {}

        if self.use_word_boundaries:
            words = self._word_split(text)
            chunks = self._chunk_by_words(words, md)
        else:
            chunks = self._chunk_by_characters(text, md)

        return chunks

    def _word_split(self, text: str) -> List[str]:
        """Split text into words, normalizing whitespace."""
        text = re.sub(r"\s+", " ", text)
        return text.split(" ")

    def _chunk_by_words(
        self, words: List[str], metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Create chunks of roughly chunk_size words with overlap."""
        step = max(1, self.chunk_size - self.overlap)
        chunks = []

        for i in range(0, len(words), step):
            chunk_words = words[max(0, i - self.overlap): i + self.chunk_size]
            if not chunk_words:
                continue

            chunk_text = " ".join(chunk_words)
            chunks.append(Chunk(
                text=chunk_text,
                metadata={
                    **metadata,
                    "strategy": self.strategy_name,
                    "word_count": len(chunk_words),
                },
                chunk_index=len(chunks),
            ))

        return chunks

    def _chunk_by_characters(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Create chunks of roughly chunk_size * 4 characters (approx token count)."""
        chars_per_chunk = self.chunk_size * 4
        chars_overlap = self.overlap * 4
        step = max(1, chars_per_chunk - chars_overlap)
        chunks = []

        for i in range(0, len(text), step):
            chunk_text = text[max(0, i - chars_overlap): i + chars_per_chunk]
            if not chunk_text.strip():
                continue

            chunks.append(Chunk(
                text=chunk_text,
                metadata={
                    **metadata,
                    "strategy": self.strategy_name,
                },
                chunk_index=len(chunks),
            ))

        return chunks
