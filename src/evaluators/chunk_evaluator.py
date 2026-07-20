"""
Chunk Evaluator — Quality Scoring for Chunking Results

Evaluates the quality of chunks produced by any strategy across multiple
dimensions. This helps compare strategies and validate the agent's decisions.

Metrics:
1. Semantic Coherence — Does each chunk contain a complete idea?
2. Boundary Quality — Are splits at logical breakpoints?
3. Size Consistency — Are chunks reasonably sized?
4. Overlap Quality — Is overlap used effectively?
5. Metadata Richness — Are chunks well-annotated?

The evaluator can work with or without an LLM (heuristic metrics are always
computed; LLM-based semantic analysis is optional).
"""

import re
import statistics
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from src.chunkers.base_chunker import Chunk
from src.agent.chunking_agent import ChunkingResult


@dataclass
class ChunkScores:
    """Per-chunk quality scores."""
    chunk_index: int
    token_count: int
    starts_with_complete_sentence: bool
    ends_with_complete_sentence: bool
    has_standalone_context: bool
    boundary_score: float  # 0-1
    metadata_richness: float  # 0-1


@dataclass
class EvaluationReport:
    """Complete evaluation report for a chunking result."""
    document_id: str
    filename: str
    strategy_used: str
    total_chunks: int

    # Aggregate scores (0-100)
    semantic_coherence_score: float
    boundary_quality_score: float
    size_consistency_score: float
    overlap_quality_score: float
    metadata_richness_score: float

    # Overall score (weighted average)
    overall_score: float

    # Detailed stats
    avg_tokens_per_chunk: float
    std_tokens_per_chunk: float
    min_chunk_tokens: int
    max_chunk_tokens: int
    chunks_with_poor_boundaries: int
    chunk_details: List[ChunkScores] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "filename": self.filename,
            "strategy_used": self.strategy_used,
            "total_chunks": self.total_chunks,
            "scores": {
                "semantic_coherence": round(self.semantic_coherence_score, 1),
                "boundary_quality": round(self.boundary_quality_score, 1),
                "size_consistency": round(self.size_consistency_score, 1),
                "overlap_quality": round(self.overlap_quality_score, 1),
                "metadata_richness": round(self.metadata_richness_score, 1),
                "overall": round(self.overall_score, 1),
            },
            "stats": {
                "avg_tokens_per_chunk": round(self.avg_tokens_per_chunk, 1),
                "std_tokens_per_chunk": round(self.std_tokens_per_chunk, 1),
                "min_chunk_tokens": self.min_chunk_tokens,
                "max_chunk_tokens": self.max_chunk_tokens,
                "chunks_with_poor_boundaries": self.chunks_with_poor_boundaries,
            },
        }

    def summary(self) -> str:
        return (
            f"[{self.filename}] Overall: {self.overall_score:.0f}/100 "
            f"({self.strategy_used}) — "
            f"Coherence: {self.semantic_coherence_score:.0f}, "
            f"Boundaries: {self.boundary_quality_score:.0f}, "
            f"Size: {self.size_consistency_score:.0f}"
        )


class ChunkEvaluator:
    """
    Evaluates chunking quality across multiple dimensions.

    Usage:
        evaluator = ChunkEvaluator()
        report = evaluator.evaluate(result)
        print(report.summary())
    """

    # Weights for overall score
    WEIGHTS = {
        "semantic_coherence": 0.35,
        "boundary_quality": 0.30,
        "size_consistency": 0.20,
        "overlap_quality": 0.05,
        "metadata_richness": 0.10,
    }

    def evaluate(self, result: ChunkingResult) -> EvaluationReport:
        """
        Evaluate the quality of a chunking result.

        Args:
            result: The ChunkingResult from the agent.

        Returns:
            EvaluationReport with detailed scores.
        """
        chunks = result.chunks
        if not chunks:
            return self._empty_report(result)

        # Evaluate each chunk
        chunk_scores = [self._evaluate_chunk(c) for c in chunks]

        # Compute aggregate scores
        semantic_coherence = self._score_semantic_coherence(chunks, chunk_scores)
        boundary_quality = self._score_boundary_quality(chunk_scores)
        size_consistency = self._score_size_consistency(chunks)
        overlap_quality = self._score_overlap_quality(chunks)
        metadata_richness = self._score_metadata_richness(chunk_scores)

        # Weighted overall
        overall = (
            self.WEIGHTS["semantic_coherence"] * semantic_coherence +
            self.WEIGHTS["boundary_quality"] * boundary_quality +
            self.WEIGHTS["size_consistency"] * size_consistency +
            self.WEIGHTS["overlap_quality"] * overlap_quality +
            self.WEIGHTS["metadata_richness"] * metadata_richness
        )

        token_counts = [c.token_count for c in chunks]

        return EvaluationReport(
            document_id=result.document_id,
            filename=result.filename,
            strategy_used=result.decision.strategy.value,
            total_chunks=len(chunks),
            semantic_coherence_score=semantic_coherence,
            boundary_quality_score=boundary_quality,
            size_consistency_score=size_consistency,
            overlap_quality_score=overlap_quality,
            metadata_richness_score=metadata_richness,
            overall_score=overall,
            avg_tokens_per_chunk=statistics.mean(token_counts) if token_counts else 0,
            std_tokens_per_chunk=statistics.stdev(token_counts) if len(token_counts) > 1 else 0,
            min_chunk_tokens=min(token_counts) if token_counts else 0,
            max_chunk_tokens=max(token_counts) if token_counts else 0,
            chunks_with_poor_boundaries=sum(
                1 for s in chunk_scores if s.boundary_score < 0.5
            ),
            chunk_details=chunk_scores,
        )

    def evaluate_all(
        self, results: List[ChunkingResult]
    ) -> List[EvaluationReport]:
        """Evaluate multiple chunking results."""
        return [self.evaluate(r) for r in results]

    def compare_strategies(
        self, reports: List[EvaluationReport]
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare performance across strategies.
        Returns average scores per strategy.
        """
        from collections import defaultdict

        strategy_scores = defaultdict(list)
        for report in reports:
            strategy_scores[report.strategy_used].append(report.overall_score)

        comparison = {}
        for strategy, scores in strategy_scores.items():
            comparison[strategy] = {
                "avg_overall": round(statistics.mean(scores), 1),
                "min_overall": round(min(scores), 1),
                "max_overall": round(max(scores), 1),
                "num_documents": len(scores),
            }

        return comparison

    # ------------------------------------------------------------------
    # Per-Chunk Evaluation
    # ------------------------------------------------------------------

    def _evaluate_chunk(self, chunk: Chunk) -> ChunkScores:
        """Score a single chunk on multiple quality dimensions."""
        text = chunk.text

        # Sentence boundary checks
        starts_complete = bool(re.match(r"^(?:[A-Z\u00C0-\u00DC]|#{1,6}\s|```|\d+\.|\*)", text))
        ends_complete = bool(re.search(r"[.!?](?:\s*```)?$", text.rstrip()))

        # Standalone context: does the chunk have enough information to stand alone?
        has_context = self._check_standalone_context(text)

        # Boundary quality
        boundary = 1.0
        if not starts_complete:
            boundary -= 0.25
        if not ends_complete:
            boundary -= 0.25
        # Penalize mid-word splits
        if re.search(r"\b\w$", text[:10]) or re.search(r"^\w+\b", text[-10:]):
            boundary -= 0.1
        if len(text) < 50:
            boundary -= 0.2  # Too small

        # Metadata richness
        meta_keys = len(chunk.metadata)
        has_heading = bool(chunk.metadata.get("section_heading") or chunk.metadata.get("llm_topic"))
        has_summary = bool(chunk.metadata.get("llm_summary"))
        metadata_score = min(1.0, (meta_keys / 10) + (0.3 if has_heading else 0) + (0.2 if has_summary else 0))

        return ChunkScores(
            chunk_index=chunk.chunk_index,
            token_count=chunk.token_count,
            starts_with_complete_sentence=starts_complete,
            ends_with_complete_sentence=ends_complete,
            has_standalone_context=has_context,
            boundary_score=max(0.0, min(1.0, boundary)),
            metadata_richness=min(1.0, metadata_score),
        )

    def _check_standalone_context(self, text: str) -> bool:
        """
        Heuristic: can this chunk be understood without surrounding context?
        Checks for references to previous content, dangling pronouns, etc.
        """
        # Negative signals: starts with lowercase, starts with conjunctions,
        # starts with pronouns that likely refer to previous content
        weak_starts = [
            r"^(?:it|they|he|she|this|that|these|those|however|therefore|thus|additionally|furthermore|moreover)\b",
            r"^(?:and|or|but|because|so|also)\b",
            r"^(?:in addition|on the other hand|as a result|consequently)\b",
        ]

        for pattern in weak_starts:
            if re.search(pattern, text.strip()[:30].lower()):
                return False

        return True

    # ------------------------------------------------------------------
    # Aggregate Scoring
    # ------------------------------------------------------------------

    def _score_semantic_coherence(
        self, chunks: List[Chunk], scores: List[ChunkScores]
    ) -> float:
        """Score how semantically coherent the chunks are."""
        if not chunks:
            return 0.0

        # Factors:
        # 1. Proportion of chunks that have standalone context
        # 2. Proportion that start/end with complete sentences
        # 3. Penalty for very tiny chunks (fragments)

        standalone_ratio = sum(1 for s in scores if s.has_standalone_context) / len(scores)
        sentence_boundary_ratio = sum(
            1 for s in scores if s.starts_with_complete_sentence and s.ends_with_complete_sentence
        ) / len(scores)
        fragment_penalty = sum(1 for c in chunks if len(c.text) < 100) / len(chunks)

        score = (
            0.4 * standalone_ratio +
            0.4 * sentence_boundary_ratio +
            0.2 * (1 - fragment_penalty)
        ) * 100

        return min(100, max(0, score))

    def _score_boundary_quality(self, scores: List[ChunkScores]) -> float:
        """Score how good the chunk boundaries are."""
        if not scores:
            return 0.0

        avg_boundary = statistics.mean(s.boundary_score for s in scores)
        return avg_boundary * 100

    def _score_size_consistency(self, chunks: List[Chunk]) -> float:
        """Score how consistent chunk sizes are (not too big, not too small)."""
        if not chunks:
            return 0.0

        token_counts = [c.token_count for c in chunks]
        mean_tokens = statistics.mean(token_counts)

        # Ideal range: 200-1000 tokens
        if mean_tokens < 50:
            return 30.0  # Too small
        if mean_tokens > 3000:
            return 40.0  # Too large

        # Coefficient of variation (lower is more consistent)
        if len(token_counts) > 1 and mean_tokens > 0:
            cv = statistics.stdev(token_counts) / mean_tokens
            # CV < 0.5 is good, CV > 1.5 is poor
            consistency = max(0, 1 - cv)
        else:
            consistency = 1.0

        # Size appropriateness (bell curve peaking at 500 tokens)
        size_score = max(0, 1 - abs(mean_tokens - 500) / 1000)

        return (0.5 * consistency + 0.5 * size_score) * 100

    def _score_overlap_quality(self, chunks: List[Chunk]) -> float:
        """Score how well overlap is used (placeholder — requires original text comparison)."""
        # This is a simplified heuristic. A full implementation would compare
        # consecutive chunks to measure actual overlap.
        if len(chunks) <= 1:
            return 80.0  # No overlap needed for single chunk

        # Check if chunks appear to have intentional overlap (repeated sentences)
        overlap_detected = 0
        for i in range(len(chunks) - 1):
            # Check if last sentence of chunk i appears at start of chunk i+1
            curr_last_sentence = re.split(r"[.!?]\s+", chunks[i].text)[-1][:50]
            next_first_sentence = re.split(r"[.!?]\s+", chunks[i + 1].text)[0][:50]
            # Simple Jaccard-like word overlap
            curr_words = set(curr_last_sentence.lower().split())
            next_words = set(next_first_sentence.lower().split())
            if curr_words and next_words:
                overlap_ratio = len(curr_words & next_words) / len(curr_words | next_words)
                if overlap_ratio > 0.3:
                    overlap_detected += 1

        overlap_ratio = overlap_detected / (len(chunks) - 1)
        # Moderate overlap is good (0.2-0.5 of chunks), too much or too little is bad
        if 0.1 < overlap_ratio < 0.6:
            return 85.0
        elif overlap_ratio > 0.8:
            return 60.0  # Too much overlap
        else:
            return 70.0  # Could benefit from more overlap

    def _score_metadata_richness(self, scores: List[ChunkScores]) -> float:
        """Score how well chunks are annotated with metadata."""
        if not scores:
            return 0.0

        avg_richness = statistics.mean(s.metadata_richness for s in scores)
        return avg_richness * 100

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _empty_report(self, result: ChunkingResult) -> EvaluationReport:
        """Return a zero-score report for empty results."""
        return EvaluationReport(
            document_id=result.document_id,
            filename=result.filename,
            strategy_used=result.decision.strategy.value,
            total_chunks=0,
            semantic_coherence_score=0,
            boundary_quality_score=0,
            size_consistency_score=0,
            overlap_quality_score=0,
            metadata_richness_score=0,
            overall_score=0,
            avg_tokens_per_chunk=0,
            std_tokens_per_chunk=0,
            min_chunk_tokens=0,
            max_chunk_tokens=0,
            chunks_with_poor_boundaries=0,
        )

    def print_report(self, report: EvaluationReport):
        """Pretty-print an evaluation report."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich.panel import Panel

            console = Console()

            # Color based on score
            def color(score):
                if score >= 80:
                    return f"[green]{score:.1f}[/green]"
                elif score >= 60:
                    return f"[yellow]{score:.1f}[/yellow]"
                return f"[red]{score:.1f}[/red]"

            console.print(Panel.fit(
                f"Overall Score: {color(report.overall_score)}/100",
                title=f"📋 Evaluation: {report.filename}"
            ))

            table = Table(title="Score Breakdown")
            table.add_column("Dimension", style="cyan")
            table.add_column("Score", justify="right")
            table.add_column("Weight")
            table.add_column("Weighted", justify="right")

            dimensions = [
                ("Semantic Coherence", report.semantic_coherence_score, self.WEIGHTS["semantic_coherence"]),
                ("Boundary Quality", report.boundary_quality_score, self.WEIGHTS["boundary_quality"]),
                ("Size Consistency", report.size_consistency_score, self.WEIGHTS["size_consistency"]),
                ("Overlap Quality", report.overlap_quality_score, self.WEIGHTS["overlap_quality"]),
                ("Metadata Richness", report.metadata_richness_score, self.WEIGHTS["metadata_richness"]),
            ]

            for name, score, weight in dimensions:
                weighted = score * weight
                table.add_row(name, color(score), f"{weight:.0%}", f"{weighted:.1f}")

            table.add_row("─" * 15, "─" * 6, "─" * 6, "─" * 8)
            table.add_row("[bold]OVERALL[/bold]", color(report.overall_score), "100%", f"{report.overall_score:.1f}")

            console.print(table)

            # Stats
            console.print(f"\n📊 Tokens: avg={report.avg_tokens_per_chunk:.0f}, "
                         f"std={report.std_tokens_per_chunk:.0f}, "
                         f"range=[{report.min_chunk_tokens}-{report.max_chunk_tokens}]")
            if report.chunks_with_poor_boundaries > 0:
                console.print(f"⚠ {report.chunks_with_poor_boundaries} chunks with poor boundaries")

        except ImportError:
            print(f"\n{'='*50}")
            print(f"Evaluation: {report.filename} ({report.strategy_used})")
            print(f"{'='*50}")
            print(f"  Overall:           {report.overall_score:.1f}/100")
            print(f"  Semantic Coherence: {report.semantic_coherence_score:.1f}")
            print(f"  Boundary Quality:   {report.boundary_quality_score:.1f}")
            print(f"  Size Consistency:   {report.size_consistency_score:.1f}")
            print(f"  Overlap Quality:    {report.overlap_quality_score:.1f}")
            print(f"  Metadata Richness:  {report.metadata_richness_score:.1f}")
            print(f"  Avg Tokens/Chunk:   {report.avg_tokens_per_chunk:.0f}")
