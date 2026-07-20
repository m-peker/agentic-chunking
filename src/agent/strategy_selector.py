"""
Strategy Selector — The AI Agent's Decision Engine

This is the heart of Agentic Chunking. The StrategySelector uses an LLM (GPT-4o)
to analyze each document and decide the optimal chunking strategy based on:

1. Document format (Markdown, HTML, Code, PDF, DOCX, Text)
2. Structural features (headings, paragraphs, code blocks, tables)
3. Content density & complexity
4. Semantic coherence requirements

The agent outputs a structured decision with confidence scores and reasoning.

Design Philosophy:
- The agent mimics how a senior ML engineer would evaluate a document
- Decisions are explainable — every selection comes with reasoning
- Confidence thresholds allow fallback behavior
- Strategy selection can be cached for similar documents
"""

import json
import os
import re
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from enum import Enum

from src.utils.helpers import count_tokens, truncate_by_tokens


class ChunkingStrategy(str, Enum):
    """All available chunking strategies the agent can select."""
    FIXED_SIZE = "fixed_size"
    RECURSIVE = "recursive"
    DOCUMENT_BASED = "document_based"
    SEMANTIC = "semantic"
    LLM_BASED = "llm_based"


@dataclass
class StrategyDecision:
    """The agent's strategy selection for a document."""
    strategy: ChunkingStrategy
    confidence: float  # 0.0 - 1.0
    reasoning: str
    document_format: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    alternative_strategies: List[Tuple[str, float]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strategy": self.strategy.value,
            "confidence": self.confidence,
            "reasoning": self.reasoning,
            "document_format": self.document_format,
            "parameters": self.parameters,
            "alternatives": [
                {"strategy": s, "confidence": c}
                for s, c in self.alternative_strategies
            ],
        }


# ============================================================================
# Document Analysis (rule-based, fast pre-screening)
# ============================================================================

@dataclass
class DocumentProfile:
    """Fast, rule-based document analysis — used as input to the LLM decision."""
    format: str
    char_count: int
    estimated_tokens: int
    has_headings: bool
    heading_count: int
    has_code_blocks: bool
    has_tables: bool
    has_lists: bool
    paragraph_count: int
    avg_paragraph_length: float
    content_density: str  # "low", "medium", "high"
    structural_score: float  # 0-1, how well-structured is this document?


def analyze_document(text: str, doc_format: str) -> DocumentProfile:
    """
    Perform fast, rule-based analysis of a document to gather features
    that the LLM will use to make its strategy decision.
    """
    lines = text.split("\n")
    char_count = len(text)
    tokens = count_tokens(text)

    # Detect headings (Markdown style #, or HTML h1-h6, or ALL CAPS lines)
    heading_pattern = re.compile(r"^(#{1,6}\s+|(?:h[1-6]>)|\b[A-Z][A-Z\s]{10,}$)")
    headings = [l for l in lines if heading_pattern.match(l.strip())]

    # Detect structural elements
    has_code_blocks = bool(re.search(r"```|^\s{4,}\S|`[^`]+`", text, re.MULTILINE))
    has_tables = bool(re.search(r"\|.*\|.*\|", text))
    has_lists = bool(re.search(r"^\s*[-*+]\s|\d+\.\s", text, re.MULTILINE))

    # Paragraph analysis
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    para_lengths = [len(p) for p in paragraphs]
    avg_para_len = sum(para_lengths) / len(para_lengths) if para_lengths else 0

    # Content density heuristic
    words = text.split()
    unique_ratio = len(set(w.lower() for w in words)) / max(len(words), 1)
    if unique_ratio > 0.7 and avg_para_len > 500:
        density = "high"
    elif unique_ratio > 0.4:
        density = "medium"
    else:
        density = "low"

    # Structural score: how well-defined is the document structure?
    structure_score = 0.0
    if headings:
        structure_score += 0.3
    if has_tables:
        structure_score += 0.15
    if has_lists:
        structure_score += 0.1
    if has_code_blocks:
        structure_score += 0.1
    if len(paragraphs) > 3 and avg_para_len > 50:
        structure_score += 0.2
    if headings and len(headings) >= 3:
        structure_score += 0.15

    return DocumentProfile(
        format=doc_format,
        char_count=char_count,
        estimated_tokens=tokens,
        has_headings=bool(headings),
        heading_count=len(headings),
        has_code_blocks=has_code_blocks,
        has_tables=has_tables,
        has_lists=has_lists,
        paragraph_count=len(paragraphs),
        avg_paragraph_length=round(avg_para_len, 1),
        content_density=density,
        structural_score=round(min(structure_score, 1.0), 2),
    )


# ============================================================================
# Heuristic Strategy Selection (fast, no LLM cost)
# ============================================================================

def select_strategy_heuristic(profile: DocumentProfile) -> StrategyDecision:
    """
    Rule-based strategy selection. Fast, free, and provides a strong baseline.
    Used as fallback when LLM is unavailable or for simple documents.

    This encodes the heuristics a senior engineer would use:
    - Highly structured formats → Document-Based
    - Dense, unstructured text → Semantic
    - Simple/short documents → Recursive
    - Very short documents → Fixed-Size
    """
    fmt = profile.format

    # Code: always use document-based (functions/classes)
    if fmt == "code":
        return StrategyDecision(
            strategy=ChunkingStrategy.DOCUMENT_BASED,
            confidence=0.95,
            reasoning="Source code files have well-defined logical boundaries (functions, classes). "
                      "Document-based chunking preserves these units for optimal retrieval.",
            document_format=fmt,
            parameters={"max_section_size": 2000},
            alternative_strategies=[
                ("recursive", 0.4),
                ("fixed_size", 0.2),
            ],
        )

    # Markdown with headings: document-based
    if fmt == "markdown" and profile.has_headings and profile.heading_count >= 2:
        return StrategyDecision(
            strategy=ChunkingStrategy.DOCUMENT_BASED,
            confidence=0.90,
            reasoning=f"Markdown document with {profile.heading_count} headings. "
                      "Document-based chunking will split by heading sections, "
                      "preserving the author's intended organization.",
            document_format=fmt,
            parameters={"max_section_size": 2000},
            alternative_strategies=[
                ("recursive", 0.55),
                ("semantic", 0.40),
            ],
        )

    # HTML: document-based
    if fmt == "html":
        return StrategyDecision(
            strategy=ChunkingStrategy.DOCUMENT_BASED,
            confidence=0.88,
            reasoning="HTML documents have semantic structure (sections, articles, divs). "
                      "Document-based chunking leverages these tags for clean splits.",
            document_format=fmt,
            parameters={"max_section_size": 2000},
            alternative_strategies=[
                ("recursive", 0.50),
                ("semantic", 0.35),
            ],
        )

    # Dense, complex text → semantic chunking
    if profile.content_density == "high" and profile.estimated_tokens > 1000:
        return StrategyDecision(
            strategy=ChunkingStrategy.SEMANTIC,
            confidence=0.78,
            reasoning=f"High-density document ({profile.estimated_tokens} tokens, "
                      f"density={profile.content_density}). Semantic chunking will identify "
                      "topic boundaries that rule-based methods would miss.",
            document_format=fmt,
            parameters={
                "similarity_threshold": 0.5,
                "min_chunk_size": 200,
                "max_chunk_size": 2000,
            },
            alternative_strategies=[
                ("recursive", 0.60),
                ("llm_based", 0.50),
            ],
        )

    # Medium complexity → recursive (good default)
    if profile.estimated_tokens > 500:
        return StrategyDecision(
            strategy=ChunkingStrategy.RECURSIVE,
            confidence=0.75,
            reasoning=f"Document with {profile.paragraph_count} paragraphs and "
                      f"{profile.estimated_tokens} tokens. Recursive chunking provides "
                      "a solid balance of structure awareness and speed.",
            document_format=fmt,
            parameters={"max_chunk_size": 1000},
            alternative_strategies=[
                ("fixed_size", 0.55),
                ("document_based", 0.45),
            ],
        )

    # Short/simple → fixed-size (fast, good enough)
    return StrategyDecision(
        strategy=ChunkingStrategy.FIXED_SIZE,
        confidence=0.70,
        reasoning=f"Short document ({profile.estimated_tokens} tokens). "
                  "Fixed-size chunking is fast and sufficient for simple content.",
        document_format=fmt,
        parameters={"chunk_size": 512, "overlap": 50},
        alternative_strategies=[("recursive", 0.65)],
    )


# ============================================================================
# LLM-Powered Strategy Selection (the real agent)
# ============================================================================

STRATEGY_SELECTION_PROMPT = """You are an expert AI agent specializing in document chunking for RAG (Retrieval-Augmented Generation) pipelines. Your job is to analyze a document and select the OPTIMAL chunking strategy.

## Available Strategies

1. **fixed_size**: Split into chunks of N tokens with overlap. Best for: simple/short docs, prototyping.
2. **recursive**: Split using prioritized separators (paragraphs → sentences → words). Best for: articles, reports, general unstructured text.
3. **document_based**: Split by format-specific elements (headings, HTML tags, code functions). Best for: Markdown, HTML, source code.
4. **semantic**: Split at topic boundaries using embedding similarity. Best for: dense, complex text with subtle transitions.
5. **llm_based**: Use an LLM to identify propositions and generate optimal chunks. Best for: critical, high-value documents.

## Document Profile

- Format: {format}
- Size: {char_count} characters (~{tokens} tokens)
- Paragraphs: {paragraph_count} (avg {avg_para_len} chars)
- Headings: {heading_count}
- Has code blocks: {has_code}
- Has tables: {has_tables}
- Has lists: {has_lists}
- Content density: {density}
- Structural score: {structure_score}/1.0

## Document Preview (first {preview_tokens} tokens)

```
{preview}
```

## Your Task

Select the ONE best strategy for this document. Consider:
- The document's format and structure
- How well chunk boundaries align with semantic meaning
- The trade-off between quality and computational cost
- Whether the structure provides natural split points

Return your decision as JSON:

```json
{{
  "strategy": "one_of_the_five_strategies",
  "confidence": 0.0_to_1.0,
  "reasoning": "2-3 sentences explaining your choice",
  "parameters": {{
    "chunk_size": 512,  // or max_chunk_size / similarity_threshold depending on strategy
    "overlap": 50  // if applicable
  }},
  "alternatives": [
    {{"strategy": "second_best", "confidence": 0.6}},
    {{"strategy": "third_best", "confidence": 0.4}}
  ]
}}
```

Output ONLY the JSON — no other text."""


class StrategySelector:
    """
    AI-powered strategy selector that chooses the best chunking strategy
    for each document. Combines fast rule-based heuristics with LLM reasoning
    for complex decisions.

    Usage:
        selector = StrategySelector(use_llm=True)
        decision = selector.select(document_text, doc_format="markdown")
        print(f"Selected: {decision.strategy} (confidence: {decision.confidence})")
    """

    def __init__(
        self,
        use_llm: bool = True,
        model: str = "gpt-4o",
        llm_confidence_threshold: float = 0.3,
        preview_tokens: int = 1500,
        cache_decisions: bool = True,
    ):
        """
        Args:
            use_llm: If True, use GPT-4o for complex decisions. Falls back to heuristics.
            model: OpenAI model for LLM decisions.
            llm_confidence_threshold: Minimum heuristic confidence to skip LLM call.
            preview_tokens: Tokens of document preview to show the LLM.
            cache_decisions: Cache decisions for identical document profiles.
        """
        self.use_llm = use_llm
        self.model = model
        self.llm_confidence_threshold = llm_confidence_threshold
        self.preview_tokens = preview_tokens
        self.cache_decisions = cache_decisions
        self._decision_cache: Dict[str, StrategyDecision] = {}

    def select(
        self,
        text: str,
        doc_format: str,
        force_llm: bool = False,
    ) -> StrategyDecision:
        """
        Analyze a document and return the optimal chunking strategy.

        Decision flow:
        1. Run fast heuristic analysis
        2. If heuristic confidence is high → return heuristic decision
        3. If heuristic confidence is low → ask LLM for a better decision
        4. If LLM fails → fall back to heuristic

        Args:
            text: The full document text.
            doc_format: Document format (markdown, html, code, pdf, docx, text).
            force_llm: If True, always use the LLM (bypass confidence threshold).

        Returns:
            StrategyDecision with the selected strategy, confidence, and reasoning.
        """
        # Step 1: Profile the document
        profile = analyze_document(text, doc_format)

        # Check cache
        cache_key = f"{doc_format}|{profile.structural_score}|{profile.content_density}|{profile.estimated_tokens}"
        if self.cache_decisions and cache_key in self._decision_cache:
            return self._decision_cache[cache_key]

        # Step 2: Get heuristic decision
        heuristic = select_strategy_heuristic(profile)

        # Step 3: Decide if we need LLM
        if not self.use_llm or (heuristic.confidence >= 0.85 and not force_llm):
            if self.cache_decisions:
                self._decision_cache[cache_key] = heuristic
            return heuristic

        # Step 4: Ask the LLM
        try:
            llm_decision = self._llm_select(text, profile)

            # Merge: use LLM if it's reasonably confident, otherwise stick with heuristic
            if llm_decision.confidence >= self.llm_confidence_threshold:
                if self.cache_decisions:
                    self._decision_cache[cache_key] = llm_decision
                return llm_decision
        except Exception as e:
            print(f"  ⚠ LLM strategy selection failed: {e}. Using heuristic.")

        if self.cache_decisions:
            self._decision_cache[cache_key] = heuristic
        return heuristic

    def _llm_select(
        self, text: str, profile: DocumentProfile
    ) -> StrategyDecision:
        """Ask the LLM to choose the best chunking strategy."""
        from openai import OpenAI

        preview = truncate_by_tokens(text, self.preview_tokens, self.model)

        prompt = STRATEGY_SELECTION_PROMPT.format(
            format=profile.format,
            char_count=profile.char_count,
            tokens=profile.estimated_tokens,
            paragraph_count=profile.paragraph_count,
            avg_para_len=profile.avg_paragraph_length,
            heading_count=profile.heading_count,
            has_code=profile.has_code_blocks,
            has_tables=profile.has_tables,
            has_lists=profile.has_lists,
            density=profile.content_density,
            structure_score=profile.structural_score,
            preview_tokens=self.preview_tokens,
            preview=preview,
        )

        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a document chunking expert. Always respond with valid JSON only."
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=500,
        )

        content = response.choices[0].message.content or "{}"

        # Parse JSON
        json_str = content.strip()
        if json_str.startswith("```"):
            lines = json_str.split("\n")
            json_str = "\n".join(lines[1:-1])

        data = json.loads(json_str)

        # Map strategy string to enum
        strategy_map = {
            "fixed_size": ChunkingStrategy.FIXED_SIZE,
            "fixed-size": ChunkingStrategy.FIXED_SIZE,
            "recursive": ChunkingStrategy.RECURSIVE,
            "document_based": ChunkingStrategy.DOCUMENT_BASED,
            "document-based": ChunkingStrategy.DOCUMENT_BASED,
            "semantic": ChunkingStrategy.SEMANTIC,
            "llm_based": ChunkingStrategy.LLM_BASED,
            "llm-based": ChunkingStrategy.LLM_BASED,
        }

        strategy_name = data.get("strategy", "recursive")
        strategy = strategy_map.get(strategy_name, ChunkingStrategy.RECURSIVE)

        return StrategyDecision(
            strategy=strategy,
            confidence=float(data.get("confidence", 0.7)),
            reasoning=data.get("reasoning", "LLM-selected strategy."),
            document_format=profile.format,
            parameters=data.get("parameters", {}),
            alternative_strategies=[
                (alt.get("strategy", ""), float(alt.get("confidence", 0)))
                for alt in data.get("alternatives", [])
            ],
        )

    def clear_cache(self):
        """Clear the decision cache."""
        self._decision_cache.clear()

    def get_cache_stats(self) -> Dict[str, int]:
        """Return cache statistics."""
        return {"cached_decisions": len(self._decision_cache)}
