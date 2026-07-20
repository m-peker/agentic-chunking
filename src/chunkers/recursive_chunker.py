"""
Recursive Chunking

Splits text using a prioritized list of separators. It first tries to split
by paragraphs (\\n\\n), then by lines (\\n), then by sentences (. ), and finally
by spaces. If any resulting chunk is still too large, the algorithm recursively
applies the next separator.

Best for:
- Unstructured text documents (articles, blog posts, research papers)
- A solid default choice that respects natural text organization

Trade-offs:
+ Adapts to document structure
+ Avoids mid-sentence cuts
- Rule-based, can miss subtle topic transitions
- May create uneven chunk sizes
"""

from typing import List, Dict, Any, Optional

from src.chunkers.base_chunker import BaseChunker, Chunk


class RecursiveChunker(BaseChunker):
    """
    Recursively splits text using a priority-ordered list of separators.

    Args:
        max_chunk_size: Maximum characters per chunk before recursing.
        separators: Priority-ordered list of separators.
        min_chunk_size: Minimum characters for a valid chunk.
    """

    DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "]

    def __init__(
        self,
        max_chunk_size: int = 1000,
        separators: Optional[List[str]] = None,
        min_chunk_size: int = 50,
    ):
        self.max_chunk_size = max_chunk_size
        self.separators = separators or self.DEFAULT_SEPARATORS
        self.min_chunk_size = min_chunk_size

    @property
    def strategy_name(self) -> str:
        return "Recursive Chunking"

    @property
    def strategy_description(self) -> str:
        sep_preview = " → ".join(repr(s) for s in self.separators[:4])
        return (
            f"Recursively splits text (max {self.max_chunk_size} chars) "
            f"using separators: {sep_preview}..."
        )

    def chunk(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        md = metadata or {}
        raw_chunks = self._recursive_split(text)
        return [
            Chunk(
                text=c,
                metadata={**md, "strategy": self.strategy_name},
                chunk_index=i,
            )
            for i, c in enumerate(raw_chunks)
        ]

    def _recursive_split(self, text: str, depth: int = 0) -> List[str]:
        """
        Recursively split text. At each depth, try the corresponding separator.
        If text is small enough, return it as a single chunk.
        """
        # Base case: text fits within max size or we've exhausted separators
        if len(text) <= self.max_chunk_size or depth >= len(self.separators):
            text = text.strip()
            return [text] if text else []

        separator = self.separators[depth]

        # If separator not found, try the next one
        if separator not in text:
            return self._recursive_split(text, depth + 1)

        # Split and merge
        parts = text.split(separator)
        merged = self._merge_splits(parts, separator)

        # Recurse on any chunks that are still too large
        final_chunks = []
        for chunk in merged:
            if len(chunk) > self.max_chunk_size:
                final_chunks.extend(self._recursive_split(chunk, depth + 1))
            elif len(chunk) >= self.min_chunk_size:
                final_chunks.append(chunk)

        return final_chunks

    def _merge_splits(self, parts: List[str], separator: str) -> List[str]:
        """
        Merge small parts together to avoid creating tiny chunks.
        Uses a greedy approach: keep adding parts while the total stays under max_chunk_size.
        """
        result = []
        buffer = ""

        for i, part in enumerate(parts):
            # Build candidate text
            if buffer:
                candidate = buffer + separator + part
            else:
                candidate = part

            if len(candidate) <= self.max_chunk_size:
                buffer = candidate
            else:
                # Buffer is full — save it and start new one
                if buffer.strip():
                    result.append(buffer.strip())
                buffer = part

        # Don't forget the last buffer
        if buffer.strip():
            result.append(buffer.strip())

        return result
