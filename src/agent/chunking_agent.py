"""
Agentic Chunking Agent — Main Orchestrator

The ChunkingAgent is the top-level coordinator that:
1. Receives a loaded document
2. Calls the StrategySelector to pick the best chunking strategy
3. Routes the document to the appropriate chunker
4. Enriches chunks with metadata
5. Returns results with full decision trace

This is the public API that consumers interact with.
"""

import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from src.agent.strategy_selector import (
    StrategySelector,
    StrategyDecision,
    ChunkingStrategy,
)
from src.chunkers.base_chunker import Chunk, BaseChunker
from src.chunkers.fixed_size_chunker import FixedSizeChunker
from src.chunkers.recursive_chunker import RecursiveChunker
from src.chunkers.document_based_chunker import DocumentBasedChunker
from src.chunkers.semantic_chunker import SemanticChunker
from src.chunkers.llm_based_chunker import LLMBasedChunker
from src.document_loaders.loader import DocumentLoader, LoadedDocument


@dataclass
class ChunkingResult:
    """Complete result of chunking a single document."""
    document_id: str
    filename: str
    document_format: str
    document_tokens: int
    decision: StrategyDecision
    chunks: List[Chunk]
    total_chunks: int
    processing_time_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "document_format": self.document_format,
            "document_tokens": self.document_tokens,
            "decision": self.decision.to_dict(),
            "total_chunks": self.total_chunks,
            "processing_time_ms": round(self.processing_time_ms, 2),
            "chunks": [c.to_dict() for c in self.chunks],
            "metadata": self.metadata,
        }

    def summary(self) -> str:
        """Human-readable one-line summary."""
        return (
            f"[{self.filename}] {self.document_tokens:,} tokens → "
            f"{self.total_chunks} chunks via {self.decision.strategy.value} "
            f"(confidence: {self.decision.confidence:.0%}, "
            f"{self.processing_time_ms:.0f}ms)"
        )


class ChunkingAgent:
    """
    The main Agentic Chunking agent.

    Usage:
        agent = ChunkingAgent(use_llm=True)

        # Single document
        result = agent.chunk_document("path/to/doc.md")

        # Batch processing
        results = agent.chunk_directory("data/input/")

        # Direct text
        result = agent.chunk_text("# My Document\\n\\nContent...", format="markdown")
    """

    def __init__(
        self,
        use_llm: bool = True,
        agent_model: str = "gpt-4o",
        embedding_model: str = "text-embedding-3-small",
        default_chunk_size: int = 512,
        default_overlap: int = 50,
    ):
        """
        Args:
            use_llm: Whether to use LLM for strategy selection.
            agent_model: OpenAI model for the strategy selector.
            embedding_model: Embedding model for semantic chunking.
            default_chunk_size: Default token count for fixed-size chunking.
            default_overlap: Default overlap for fixed-size chunking.
        """
        self.use_llm = use_llm
        self.agent_model = agent_model
        self.embedding_model = embedding_model
        self.default_chunk_size = default_chunk_size
        self.default_overlap = default_overlap

        # Initialize components
        self.selector = StrategySelector(
            use_llm=use_llm,
            model=agent_model,
        )
        self.loader = DocumentLoader()

        # Initialize chunkers (created on first use)
        self._chunkers: Dict[ChunkingStrategy, BaseChunker] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chunk_document(self, filepath: str) -> ChunkingResult:
        """
        Load and chunk a single document file.

        Args:
            filepath: Path to the document.

        Returns:
            ChunkingResult with decision trace and chunks.
        """
        # Load
        doc = self.loader.load(filepath)

        # Generate document ID
        from src.utils.helpers import generate_document_id
        doc_id = generate_document_id(doc.raw_text)

        # Chunk
        return self._chunk_loaded_document(doc, doc_id)

    def chunk_directory(
        self, directory: str, recursive: bool = True
    ) -> List[ChunkingResult]:
        """
        Load and chunk all documents in a directory.

        Args:
            directory: Path to the directory.
            recursive: Search subdirectories.

        Returns:
            List of ChunkingResult for each document.
        """
        documents = self.loader.load_directory(directory, recursive=recursive)

        results = []
        for doc in documents:
            from src.utils.helpers import generate_document_id
            doc_id = generate_document_id(doc.raw_text)
            result = self._chunk_loaded_document(doc, doc_id)
            results.append(result)

        return results

    def chunk_text(
        self,
        text: str,
        format: str = "text",
        filename: str = "inline_document",
    ) -> ChunkingResult:
        """
        Chunk raw text directly (no file loading).

        Args:
            text: Document text content.
            format: Document format hint.
            filename: Identifier for the document.

        Returns:
            ChunkingResult with decision trace and chunks.
        """
        from src.utils.helpers import generate_document_id, count_tokens

        doc_id = generate_document_id(text)
        doc = LoadedDocument(
            filepath=f"inline://{filename}",
            filename=filename,
            format=format,
            raw_text=text,
            metadata={"format": format, "source": "inline"},
            token_count=count_tokens(text),
        )

        return self._chunk_loaded_document(doc, doc_id)

    # ------------------------------------------------------------------
    # Core Processing
    # ------------------------------------------------------------------

    def _chunk_loaded_document(
        self, doc: LoadedDocument, doc_id: str
    ) -> ChunkingResult:
        """Internal: chunk a loaded document with full processing pipeline."""
        start_time = time.perf_counter()

        # Step 1: Agent selects strategy
        decision = self.selector.select(
            text=doc.raw_text,
            doc_format=doc.format,
        )

        # Step 2: Get the appropriate chunker
        chunker = self._get_chunker(decision)

        # Step 3: Chunk the document
        chunks = chunker.chunk(
            text=doc.raw_text,
            metadata={
                "document_id": doc_id,
                "filename": doc.filename,
                "format": doc.format,
                "source_filepath": doc.filepath,
            },
        )

        # Step 4: Enrich chunks with additional metadata
        for chunk in chunks:
            chunk.metadata["agent_decision"] = decision.strategy.value
            chunk.metadata["agent_confidence"] = decision.confidence

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return ChunkingResult(
            document_id=doc_id,
            filename=doc.filename,
            document_format=doc.format,
            document_tokens=doc.token_count,
            decision=decision,
            chunks=chunks,
            total_chunks=len(chunks),
            processing_time_ms=elapsed_ms,
            metadata={
                "agent_model": self.agent_model if self.use_llm else "heuristic",
                "chunker_used": chunker.strategy_name,
            },
        )

    def _get_chunker(self, decision: StrategyDecision) -> BaseChunker:
        """Get or create the appropriate chunker for a strategy decision."""
        strategy = decision.strategy

        if strategy not in self._chunkers:
            params = decision.parameters

            if strategy == ChunkingStrategy.FIXED_SIZE:
                self._chunkers[strategy] = FixedSizeChunker(
                    chunk_size=params.get("chunk_size", self.default_chunk_size),
                    overlap=params.get("overlap", self.default_overlap),
                )
            elif strategy == ChunkingStrategy.RECURSIVE:
                self._chunkers[strategy] = RecursiveChunker(
                    max_chunk_size=params.get("max_chunk_size", 1000),
                )
            elif strategy == ChunkingStrategy.DOCUMENT_BASED:
                self._chunkers[strategy] = DocumentBasedChunker(
                    format=decision.document_format,
                    max_section_size=params.get("max_section_size", 2000),
                )
            elif strategy == ChunkingStrategy.SEMANTIC:
                self._chunkers[strategy] = SemanticChunker(
                    embedding_model=self.embedding_model,
                    similarity_threshold=params.get("similarity_threshold", 0.5),
                    min_chunk_size=params.get("min_chunk_size", 200),
                    max_chunk_size=params.get("max_chunk_size", 2000),
                )
            elif strategy == ChunkingStrategy.LLM_BASED:
                self._chunkers[strategy] = LLMBasedChunker(
                    model=self.agent_model,
                    chunk_size_target=params.get("chunk_size_target", 500),
                )

        return self._chunkers[strategy]

    # ------------------------------------------------------------------
    # Results Export
    # ------------------------------------------------------------------

    def export_results(
        self,
        results: List[ChunkingResult],
        output_dir: str = "data/output",
    ):
        """Export chunking results to JSON files."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        for result in results:
            output_file = out_path / f"{result.document_id}_chunks.json"
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, ensure_ascii=False, indent=2)

        # Also write a summary
        summary = {
            "total_documents": len(results),
            "total_chunks": sum(r.total_chunks for r in results),
            "strategy_distribution": {},
            "results": [r.summary() for r in results],
        }

        for r in results:
            strat = r.decision.strategy.value
            summary["strategy_distribution"][strat] = \
                summary["strategy_distribution"].get(strat, 0) + 1

        summary_file = out_path / "_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\n✓ Exported {len(results)} results to {output_dir}/")

    def print_results_table(self, results: List[ChunkingResult]):
        """Print a formatted table of results using Rich if available."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.panel import Panel

            console = Console()
            total_chunks = sum(r.total_chunks for r in results)
            total_tokens = sum(r.document_tokens for r in results)

            console.print(Panel.fit(
                f"[bold]Agentic Chunking Complete[/bold]\n"
                f"Documents: {len(results)} | Total Tokens: {total_tokens:,} | Total Chunks: {total_chunks}",
                title="📊 Pipeline Summary"
            ))

            table = Table(title="Per-Document Results", show_lines=True)
            table.add_column("Document", style="cyan", max_width=30)
            table.add_column("Format", style="magenta")
            table.add_column("Tokens", justify="right")
            table.add_column("Strategy", style="green")
            table.add_column("Conf", justify="right")
            table.add_column("Chunks", justify="right")
            table.add_column("Time", justify="right")
            table.add_column("Reasoning", style="dim", max_width=40)

            for r in results:
                table.add_row(
                    r.filename[:30],
                    r.document_format,
                    f"{r.document_tokens:,}",
                    r.decision.strategy.value,
                    f"{r.decision.confidence:.0%}",
                    str(r.total_chunks),
                    f"{r.processing_time_ms:.0f}ms",
                    r.decision.reasoning[:80] + ("..." if len(r.decision.reasoning) > 80 else ""),
                )

            console.print(table)

            # Strategy distribution
            from collections import Counter
            dist = Counter(r.decision.strategy.value for r in results)
            console.print("\n[bold]Strategy Distribution:[/bold]")
            for strat, count in dist.most_common():
                bar = "█" * (count * 3)
                console.print(f"  {strat}: {count} {bar}")

        except ImportError:
            print(f"\n{'='*60}")
            print(f"Agentic Chunking Results — {len(results)} documents")
            print(f"{'='*60}")
            for r in results:
                print(f"  {r.summary()}")
