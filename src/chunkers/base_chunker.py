"""
Base Chunker — Abstract base class for all chunking strategies.

All chunkers must implement the chunk() method and provide a strategy_name.
Each chunker receives document text plus optional metadata and returns a list
of dictionaries containing:
    - text: the chunk content
    - metadata: enriched metadata (strategy name, chunk index, token count, etc.)
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class Chunk:
    """Standardized chunk output from any chunking strategy."""
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_index: int = 0
    token_count: int = 0

    def __post_init__(self):
        if not self.token_count and self.text:
            from src.utils.helpers import count_tokens
            self.token_count = count_tokens(self.text)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "metadata": self.metadata,
            "chunk_index": self.chunk_index,
            "token_count": self.token_count,
        }


class BaseChunker(ABC):
    """
    Abstract base class for all chunking strategies.

    Subclasses must implement:
        - chunk(text, metadata) → List[Chunk]
        - strategy_name (property)
        - strategy_description (property)
    """

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        """Split text into chunks. Must be implemented by all strategies."""
        ...

    @property
    @abstractmethod
    def strategy_name(self) -> str:
        """Human-readable strategy name."""
        ...

    @property
    def strategy_description(self) -> str:
        """Brief description of how this strategy works."""
        return "Base chunking strategy."

    def __repr__(self) -> str:
        return f"<{self.strategy_name}>"
