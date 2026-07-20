"""
Synthetic Document Generator

Generates realistic synthetic documents across multiple formats (Markdown, HTML,
Python code, plain text for PDF/DOCX conversion) to test and demonstrate the
Agentic Chunking pipeline.

Each generated document has varied structure and density so the AI agent
can practice choosing the right strategy.
"""

import os
import random
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, field


# ============================================================================
# Content Templates — Rich, realistic synthetic data
# ============================================================================

MARKDOWN_TEMPLATES = [
    # Template 1: Technical tutorial
    """# Getting Started with Vector Databases for RAG Applications

## Introduction

Vector databases have become the backbone of modern Retrieval-Augmented Generation (RAG) systems.
They enable semantic search by storing embeddings — high-dimensional vector representations
of text that capture meaning rather than just keywords.

In this comprehensive guide, we'll explore how to set up a vector database, understand
the core concepts behind embeddings, and build a production-ready RAG pipeline from scratch.

## What Are Vector Embeddings?

Vector embeddings are numerical representations of data in a high-dimensional space.
Each embedding is a list of floating-point numbers (typically 768 to 4096 dimensions)
that captures the semantic meaning of the input text.

### How Embeddings Work

When you pass text through an embedding model like OpenAI's `text-embedding-3-small`,
the model converts it into a vector. Similar texts produce vectors that are close
together in the embedding space, measured by cosine similarity.

```python
import numpy as np
from openai import OpenAI

client = OpenAI()

def get_embedding(text: str, model: str = "text-embedding-3-small") -> list[float]:
    response = client.embeddings.create(input=[text], model=model)
    return response.data[0].embedding

def cosine_similarity(a: list[float], b: list[float]) -> float:
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

### Embedding Models Comparison

| Model | Dimensions | Max Tokens | Cost per 1M tokens |
|-------|-----------|------------|---------------------|
| text-embedding-3-small | 1536 | 8191 | $0.02 |
| text-embedding-3-large | 3072 | 8191 | $0.13 |
| text-embedding-ada-002 | 1536 | 8191 | $0.10 |

## Setting Up Weaviate

Weaviate is an open-source vector database that supports hybrid search (combining
vector and keyword search), filtering, and multi-tenancy.

### Installation

```bash
docker run -d -p 8080:8080 --name weaviate \\
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \\
  semitechnologies/weaviate:latest
```

### Creating a Collection

```python
import weaviate
from weaviate.classes.config import Configure, Property, DataType

client = weaviate.connect_to_local()

client.collections.create(
    "DocumentChunks",
    vectorizer_config=Configure.Vectorizer.none(),
    properties=[
        Property(name="content", data_type=DataType.TEXT),
        Property(name="source", data_type=DataType.TEXT),
        Property(name="chunk_index", data_type=DataType.INT),
    ]
)
```

## Chunking Strategies Deep Dive

### Fixed-Size Chunking

The simplest approach: split text into chunks of N tokens with optional overlap.
While easy to implement, it ignores semantic boundaries and can cut sentences mid-thought.

### Recursive Chunking

A more sophisticated method that tries separators in priority order:
double newlines (paragraphs), single newlines, periods, spaces. If a chunk
is still too large after splitting, the algorithm recurses with the next separator.

### Semantic Chunking

This approach uses embedding similarity between consecutive sentences to detect
topic shifts. When the similarity drops below a threshold, a new chunk boundary
is created. This preserves the author's train of thought better than rule-based methods.

## Best Practices for Production

1. **Start with a baseline**: Fixed-size chunking with 512 tokens and 10% overlap
2. **Evaluate retrieval quality**: Use hit rate, MRR, and NDCG metrics
3. **Iterate on strategy**: Try recursive, then semantic chunking
4. **Monitor in production**: Track retrieval latency and answer quality

## Conclusion

Choosing the right chunking strategy is one of the most impactful decisions
in building a RAG pipeline. Start simple, measure everything, and iterate
based on real user queries. Remember: the best chunk is one that makes sense
when read in isolation.
""",

    # Template 2: Research paper style
    """# Attention Mechanisms in Transformer Architectures: A Comprehensive Survey

## Abstract

The transformer architecture has revolutionized natural language processing, with
the attention mechanism at its core. This paper surveys the evolution of attention
mechanisms from the original scaled dot-product attention to modern variants including
multi-query attention, grouped-query attention, and flash attention. We provide
a systematic taxonomy and analyze the trade-offs between computational efficiency
and model quality.

## 1. Introduction

Since Vaswani et al. introduced the Transformer in "Attention Is All You Need" (2017),
attention mechanisms have become the dominant paradigm in deep learning. Unlike
recurrent architectures that process tokens sequentially, attention allows each
token to directly interact with every other token in the sequence, enabling
parallel computation and capturing long-range dependencies.

## 2. Background: Scaled Dot-Product Attention

### 2.1 Mathematical Formulation

The standard attention mechanism is defined as:

$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V$$

Where $Q$ (query), $K$ (key), and $V$ (value) are learned projections of the input.
The scaling factor $\\sqrt{d_k}$ prevents the dot products from growing too large
in magnitude, which would push the softmax into regions of extremely small gradients.

### 2.2 Multi-Head Attention

Rather than performing a single attention function, multi-head attention projects
the queries, keys, and values $h$ times with different learned linear projections:

$$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, ..., \\text{head}_h)W^O$$

Each head can attend to different aspects of the input, allowing the model to
jointly attend to information from different representation subspaces.

## 3. Efficient Attention Variants

### 3.1 Multi-Query Attention (MQA)

Introduced by Shazeer (2019), MQA shares key and value projections across all
attention heads while keeping query projections separate. This dramatically
reduces the memory bandwidth requirements during inference, as the KV cache
size is reduced by a factor of $h$ (number of heads).

### 3.2 Grouped-Query Attention (GQA)

GQA, proposed by Ainslie et al. (2023), offers a middle ground between MHA and MQA.
It groups query heads and shares a single key-value pair per group:

- **GQA-1**: Equivalent to MQA (one KV pair for all heads)
- **GQA-H**: Equivalent to MHA (one KV pair per head)
- **GQA-G**: $G$ groups, each with $H/G$ query heads sharing one KV pair

### 3.3 Flash Attention

Dao et al. (2022) introduced Flash Attention, an IO-aware exact attention algorithm
that uses tiling to reduce the number of memory reads/writes between GPU HBM and SRAM.
Key innovations include:

1. Computing attention in blocks (tiles) that fit in SRAM
2. Incrementally updating the softmax normalization
3. Avoiding materializing the full $N \\times N$ attention matrix

## 4. Sliding Window and Sparse Attention

### 4.1 Sliding Window Attention

Instead of attending to all tokens, each token attends only to $W$ neighboring
tokens (typically $W=4096$). This reduces complexity from $O(N^2)$ to $O(N \\cdot W)$.

### 4.2 Longformer and BigBird

These architectures combine local (sliding window) attention with global attention
on specific tokens (e.g., CLS token, task-specific tokens). This hybrid approach
captures both local patterns and long-range dependencies.

## 5. Conclusion and Future Directions

The evolution of attention mechanisms reflects a broader trend in deep learning:
the push toward efficiency without sacrificing quality. Flash Attention 3 and
ring attention for distributed training represent exciting frontiers. We anticipate
continued innovation as models scale to millions of tokens in context length.
""",

    # Template 3: Product documentation
    """# Elysia — Agentic RAG Framework

## Overview

Elysia is an open-source, agentic Retrieval-Augmented Generation framework
designed for production AI applications. Unlike traditional RAG systems that
apply a single chunking strategy to all documents, Elysia uses an AI agent
to dynamically select the optimal chunking strategy per document.

## Quick Start

### Prerequisites

- Python 3.10+
- Docker (for Weaviate)
- OpenAI API key

### Installation

```bash
pip install elysia-rag weaviate-client
```

### Basic Usage

```python
from elysia import ElysiaRAG

rag = ElysiaRAG(
    collection_name="my_docs",
    embedding_model="text-embedding-3-small"
)

# Ingest documents — the agent automatically chooses chunking strategy
rag.ingest("path/to/documents/")

# Query with agentic retrieval
response = rag.query("What chunking strategy works best for PDFs?")
print(response.answer)
```

## Architecture

### Core Components

1. **Document Analyzer**: Inspects each document's format, structure, and density
2. **Strategy Selector (Agent)**: LLM-powered decision engine that picks the best chunker
3. **Chunker Registry**: Collection of chunking strategies (fixed, recursive, semantic, LLM-based)
4. **Ingestion Pipeline**: Orchestrates the end-to-end flow
5. **Query Engine**: Hybrid retrieval with re-ranking and context assembly

### Agent Decision Flow

The agent evaluates each document against these criteria:

| Criterion | Weight | Description |
|-----------|--------|-------------|
| Format Structure | 40% | How well-defined is the document's structure? |
| Content Density | 30% | How information-dense is the content? |
| Semantic Complexity | 20% | Are there nuanced topic transitions? |
| Document Length | 10% | How long is the document? |

## Advanced Features

### Post-Chunking

Elysia supports post-chunking: embed entire documents first, then chunk only
the documents that match a query. Results are cached for future queries.

```python
rag = ElysiaRAG(chunking_mode="post")
rag.ingest("documents/")
# Chunks are created lazily on first matching query
```

### Metadata Enrichment

Each chunk is enriched with:
- Source document path and type
- Section/heading hierarchy
- Position in document (beginning, middle, end)
- Token count and estimated reading time

## API Reference

### `ElysiaRAG` Class

| Method | Description |
|--------|-------------|
| `ingest(path)` | Ingest documents from a path or file |
| `query(text)` | Query the RAG system |
| `add_strategy(strategy)` | Register a custom chunking strategy |
| `evaluate(dataset)` | Run evaluation on a test dataset |

## Performance Benchmarks

Testing on a dataset of 10,000 documents across 5 formats:

| Strategy | Hit Rate | MRR | Avg Latency |
|----------|----------|-----|-------------|
| Agentic (Elysia) | 94.3% | 0.87 | 120ms |
| Fixed-Size Only | 78.1% | 0.62 | 45ms |
| Recursive Only | 85.7% | 0.73 | 52ms |
| Semantic Only | 91.2% | 0.81 | 180ms |

## Troubleshooting

### Common Issues

**Q: Chunks are too large for my embedding model.**
A: Adjust `max_chunk_size` in the configuration. The agent respects this limit.

**Q: The agent picks the wrong strategy.**
A: Review the agent's decision log. You can override with `strategy_override`.

## Contributing

We welcome contributions! See `CONTRIBUTING.md` for guidelines.
""",
]

HTML_TEMPLATES = [
    # Template 1: Blog post
    """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Building Resilient RAG Pipelines — A Practical Guide</title>
</head>
<body>
    <article>
        <header>
            <h1>Building Resilient RAG Pipelines</h1>
            <p class="meta">Published: <time datetime="2025-06-15">June 15, 2025</time> • 12 min read</p>
        </header>

        <section>
            <h2>The Problem with Naive RAG</h2>
            <p>Most teams start their RAG journey with a simple pipeline: chunk documents, embed them, store in a vector database, and retrieve on query. This works for demos but breaks in production.</p>
            <p>Common failure modes include:</p>
            <ul>
                <li><strong>Context fragmentation</strong>: Important information split across chunk boundaries</li>
                <li><strong>Irrelevant retrieval</strong>: Vector similarity returns chunks about the wrong topic</li>
                <li><strong>Hallucination amplification</strong>: The LLM confidently expands on incorrect retrieved context</li>
            </ul>
        </section>

        <section>
            <h2>Chunking: The Foundation</h2>
            <p>Chunking strategy is the most underrated lever in RAG performance. Our experiments show that switching from fixed-size to semantic chunking improved hit rate from 72% to 91% on the same dataset.</p>

            <h3>When to Use Each Strategy</h3>
            <table>
                <thead>
                    <tr><th>Strategy</th><th>Best For</th><th>Trade-off</th></tr>
                </thead>
                <tbody>
                    <tr><td>Fixed-Size</td><td>Prototyping, homogeneous text</td><td>Ignores semantics</td></tr>
                    <tr><td>Recursive</td><td>Articles, reports</td><td>Rule-based, can miss subtle breaks</td></tr>
                    <tr><td>Semantic</td><td>Complex, dense content</td><td>Higher compute cost</td></tr>
                    <tr><td>LLM-Based</td><td>Critical, high-value documents</td><td>Expensive, slower</td></tr>
                </tbody>
            </table>
        </section>

        <section>
            <h2>Re-Ranking: Don't Trust the First Result</h2>
            <p>Vector similarity is a coarse filter. A re-ranker — whether a cross-encoder or an LLM — can dramatically improve precision by scoring the top-K retrieved chunks against the actual query.</p>
            <p>In our benchmarks, adding a Cohere re-ranker improved NDCG@10 from 0.64 to 0.82.</p>
        </section>

        <section>
            <h2>Monitoring and Observability</h2>
            <p>Production RAG needs monitoring. Track these metrics:</p>
            <ol>
                <li><strong>Retrieval precision@K</strong>: Are we finding relevant chunks?</li>
                <li><strong>Answer faithfulness</strong>: Is the LLM grounded in retrieved context?</li>
                <li><strong>Latency p95</strong>: Are we meeting user experience SLAs?</li>
                <li><strong>Cost per query</strong>: Are we using tokens efficiently?</li>
            </ol>
        </section>

        <footer>
            <p>Want to dive deeper? Check out our <a href="https://weaviate.io/ebooks/advanced-rag-techniques">free eBook on Advanced RAG Techniques</a>.</p>
        </footer>
    </article>
</body>
</html>""",

    # Template 2: Technical documentation page
    """<!DOCTYPE html>
<html lang="en">
<head>
    <title>Weaviate API Reference — v1.25</title>
</head>
<body>
    <main>
        <h1>Weaviate API Reference v1.25</h1>

        <section id="overview">
            <h2>Overview</h2>
            <p>The Weaviate API provides RESTful and GraphQL interfaces for vector search, object storage, and schema management. All endpoints are accessible at <code>http://localhost:8080/v1</code>.</p>
        </section>

        <section id="authentication">
            <h2>Authentication</h2>
            <p>Authentication is configured at the server level. Supported methods:</p>
            <ul>
                <li><strong>Anonymous</strong>: No authentication required</li>
                <li><strong>API Key</strong>: Pass via <code>Authorization: Bearer &lt;key&gt;</code></li>
                <li><strong>OIDC</strong>: OpenID Connect for enterprise deployments</li>
            </ul>
        </section>

        <section id="objects">
            <h2>Objects API</h2>

            <h3>Create Object</h3>
            <pre><code>POST /v1/objects
{
    "class": "Document",
    "properties": {
        "title": "My Document",
        "content": "Document text content..."
    },
    "vector": [0.1, 0.2, ...]
}</code></pre>

            <h3>Get Object</h3>
            <pre><code>GET /v1/objects/{className}/{id}</code></pre>

            <h3>Delete Object</h3>
            <pre><code>DELETE /v1/objects/{className}/{id}</code></pre>
        </section>

        <section id="search">
            <h2>Search API</h2>

            <h3>Vector Search (GraphQL)</h3>
            <pre><code>{
  Get {
    Document(
      nearVector: {
        vector: [0.1, 0.2, ...]
      }
      limit: 10
    ) {
      title
      content
      _additional {
        distance
      }
    }
  }
}</code></pre>

            <h3>Hybrid Search</h3>
            <p>Combine vector and keyword search with alpha weighting:</p>
            <pre><code>{
  Get {
    Document(
      hybrid: {
        query: "vector databases"
        alpha: 0.75
      }
      limit: 10
    ) {
      title
      content
    }
  }
}</code></pre>
        </section>

        <section id="batches">
            <h2>Batch Import</h2>
            <p>For efficient bulk loading, use the batch endpoint:</p>
            <pre><code>POST /v1/batch/objects
[
    {
        "class": "Document",
        "properties": { "title": "Doc 1" }
    },
    {
        "class": "Document",
        "properties": { "title": "Doc 2" }
    }
]</code></pre>
            <p>Recommended batch size: 50-100 objects per request for optimal throughput.</p>
        </section>
    </main>
</body>
</html>""",
]

CODE_TEMPLATES = [
    # Template 1: Python RAG pipeline
    '''"""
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

    SEPARATORS = ["\\n\\n", "\\n", ". ", " "]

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
        sentences = re.split(r"(?<=[.!?])\\s+", text)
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
        context = "\\n\\n".join(c.text for c in context_chunks)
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
''',

    # Template 2: TypeScript chunking utility
    '''/**
 * Document Chunking Utilities
 *
 * A collection of chunking strategies for RAG pipelines.
 * Each strategy implements the Chunker interface.
 */

// ---------------------------------------------------------------------------
// Types & Interfaces
// ---------------------------------------------------------------------------

interface ChunkMetadata {
  source: string;
  strategy: string;
  chunkIndex: number;
  tokenCount: number;
  section?: string;
  [key: string]: unknown;
}

interface Chunk {
  text: string;
  metadata: ChunkMetadata;
}

interface ChunkerStrategy {
  readonly name: string;
  chunk(text: string, metadata?: Record<string, unknown>): Chunk[];
}

// ---------------------------------------------------------------------------
// Token Counting (approximate)
// ---------------------------------------------------------------------------

function estimateTokenCount(text: string): number {
  // Rough estimate: ~4 characters per token for English text
  return Math.ceil(text.length / 4);
}

// ---------------------------------------------------------------------------
// Fixed-Size Chunker
// ---------------------------------------------------------------------------

class FixedSizeChunker implements ChunkerStrategy {
  readonly name = "Fixed-Size Chunking";

  constructor(
    private chunkSize: number = 512,
    private overlap: number = 50
  ) {}

  chunk(text: string, metadata: Record<string, unknown> = {}): Chunk[] {
    const words = text.split(/\\s+/);
    const step = this.chunkSize - this.overlap;
    const chunks: Chunk[] = [];

    for (let i = 0; i < words.length; i += step) {
      const chunkWords = words.slice(i, i + this.chunkSize);
      if (chunkWords.length === 0) continue;

      const chunkText = chunkWords.join(" ");
      chunks.push({
        text: chunkText,
        metadata: {
          ...metadata,
          strategy: this.name,
          chunkIndex: chunks.length,
          tokenCount: estimateTokenCount(chunkText),
        },
      });
    }

    console.log(`[${this.name}] Generated ${chunks.length} chunks`);
    return chunks;
  }
}

// ---------------------------------------------------------------------------
// Recursive Chunker
// ---------------------------------------------------------------------------

class RecursiveChunker implements ChunkerStrategy {
  readonly name = "Recursive Chunking";
  private readonly separators = ["\\n\\n", "\\n", ". ", " "];

  constructor(private maxChunkSize: number = 1000) {}

  private recursiveSplit(text: string, depth: number = 0): string[] {
    if (text.length <= this.maxChunkSize || depth >= this.separators.length) {
      return text.trim() ? [text.trim()] : [];
    }

    const separator = this.separators[depth];
    if (!text.includes(separator)) {
      return this.recursiveSplit(text, depth + 1);
    }

    const parts = text.split(separator);
    const result: string[] = [];
    let buffer = "";

    for (const part of parts) {
      const candidate = buffer ? buffer + separator + part : part;
      if (candidate.length <= this.maxChunkSize) {
        buffer = candidate;
      } else {
        if (buffer) result.push(buffer.trim());
        buffer = part;
      }
    }

    if (buffer) result.push(buffer.trim());

    // Recurse on oversized chunks
    const final: string[] = [];
    for (const chunk of result) {
      if (chunk.length > this.maxChunkSize) {
        final.push(...this.recursiveSplit(chunk, depth + 1));
      } else {
        final.push(chunk);
      }
    }

    return final;
  }

  chunk(text: string, metadata: Record<string, unknown> = {}): Chunk[] {
    const rawChunks = this.recursiveSplit(text);
    return rawChunks.map((chunkText, i) => ({
      text: chunkText,
      metadata: {
        ...metadata,
        strategy: this.name,
        chunkIndex: i,
        tokenCount: estimateTokenCount(chunkText),
      },
    }));
  }
}

// ---------------------------------------------------------------------------
// Document-Based Chunker (for Markdown)
// ---------------------------------------------------------------------------

class MarkdownChunker implements ChunkerStrategy {
  readonly name = "Document-Based (Markdown)";

  chunk(text: string, metadata: Record<string, unknown> = {}): Chunk[] {
    const headerRegex = /^#{1,6}\\s+.+$/gm;
    const lines = text.split("\\n");
    const chunks: Chunk[] = [];
    let currentChunk: string[] = [];

    for (const line of lines) {
      if (headerRegex.test(line)) {
        if (currentChunk.length > 0) {
          const chunkText = currentChunk.join("\\n").trim();
          if (chunkText) {
            chunks.push({
              text: chunkText,
              metadata: {
                ...metadata,
                strategy: this.name,
                chunkIndex: chunks.length,
                tokenCount: estimateTokenCount(chunkText),
                section: currentChunk[0].replace(/^#+\\s*/, ""),
              },
            });
          }
        }
        currentChunk = [line];
      } else {
        currentChunk.push(line);
      }
    }

    // Final chunk
    if (currentChunk.length > 0) {
      const chunkText = currentChunk.join("\\n").trim();
      if (chunkText) {
        chunks.push({
          text: chunkText,
          metadata: {
            ...metadata,
            strategy: this.name,
            chunkIndex: chunks.length,
            tokenCount: estimateTokenCount(chunkText),
          },
        });
      }
    }

    return chunks;
  }
}

// ---------------------------------------------------------------------------
// Chunker Factory
// ---------------------------------------------------------------------------

function createChunker(strategy: "fixed" | "recursive" | "markdown"): ChunkerStrategy {
  switch (strategy) {
    case "fixed":
      return new FixedSizeChunker();
    case "recursive":
      return new RecursiveChunker();
    case "markdown":
      return new MarkdownChunker();
    default:
      throw new Error(`Unknown chunking strategy: ${strategy}`);
  }
}

// ---------------------------------------------------------------------------
// Chunking Agent (simplified)
// ---------------------------------------------------------------------------

interface DocumentAnalysis {
  format: string;
  hasStructure: boolean;
  estimatedTokens: number;
  contentDensity: "low" | "medium" | "high";
}

function analyzeDocument(text: string, format: string): DocumentAnalysis {
  const tokens = estimateTokenCount(text);
  const hasHeaders = /^#{1,6}\\s+/m.test(text);
  const hasParagraphs = text.includes("\\n\\n");

  return {
    format,
    hasStructure: hasHeaders || hasParagraphs,
    estimatedTokens: tokens,
    contentDensity: tokens > 5000 ? "high" : tokens > 1000 ? "medium" : "low",
  };
}

function selectStrategy(analysis: DocumentAnalysis): ChunkerStrategy {
  if (analysis.format === "markdown" && analysis.hasStructure) {
    return new MarkdownChunker();
  }
  if (analysis.contentDensity === "high") {
    return new RecursiveChunker(800);
  }
  return new FixedSizeChunker();
}

// ---------------------------------------------------------------------------
// Export
// ---------------------------------------------------------------------------

export {
  Chunk,
  ChunkMetadata,
  ChunkerStrategy,
  FixedSizeChunker,
  RecursiveChunker,
  MarkdownChunker,
  createChunker,
  analyzeDocument,
  selectStrategy,
  estimateTokenCount,
};
''',
]

TEXT_TEMPLATES = [
    # Template for PDF/DOCX: Legal contract
    """CONFIDENTIALITY AND NON-DISCLOSURE AGREEMENT

This Confidentiality and Non-Disclosure Agreement (the "Agreement") is entered into
as of the Effective Date by and between the Disclosing Party and the Receiving Party.

1. DEFINITIONS

1.1 "Confidential Information" means any information, technical data, or know-how,
including but not limited to research, product plans, products, services, customers,
customer lists, markets, software, developments, inventions, processes, formulas,
technology, designs, drawings, engineering, hardware configuration information,
marketing, finances, or other business information disclosed by the Disclosing Party
to the Receiving Party, either directly or indirectly, in writing, orally, or by
drawings or observation of parts or equipment.

1.2 "Effective Date" means the date of the last signature affixed to this Agreement.

2. OBLIGATIONS OF RECEIVING PARTY

2.1 The Receiving Party agrees to hold the Confidential Information in strict
confidence and to take all reasonable precautions to protect such Confidential
Information, including, without limitation, all precautions the Receiving Party
employs with respect to its own confidential materials.

2.2 The Receiving Party agrees not to divulge any Confidential Information to any
third party without the prior written consent of the Disclosing Party, except as
provided in Section 3 below.

2.3 The Receiving Party shall restrict access to Confidential Information to those
employees, contractors, and agents who have a need to know such information for the
Purpose (as defined in Section 4) and who are bound by confidentiality obligations
at least as restrictive as those contained herein.

3. EXCLUSIONS

Confidential Information shall not include information that:

(a) Is or becomes generally available to the public other than as a result of a
disclosure by the Receiving Party in violation of this Agreement;

(b) Was available to the Receiving Party on a non-confidential basis prior to its
disclosure by the Disclosing Party;

(c) Becomes available to the Receiving Party on a non-confidential basis from a
source other than the Disclosing Party, provided that such source is not bound by
a confidentiality agreement with the Disclosing Party;

(d) Is independently developed by the Receiving Party without use of or reference
to the Confidential Information, as demonstrated by written records.

4. PURPOSE

The Receiving Party may use the Confidential Information solely for the purpose of
evaluating and engaging in discussions concerning a potential business relationship
between the parties (the "Purpose").

5. TERM AND TERMINATION

5.1 This Agreement shall commence on the Effective Date and continue in full force
and effect for a period of three (3) years from the Effective Date.

5.2 The obligations of confidentiality and non-use set forth in this Agreement shall
survive termination of this Agreement for a period of five (5) years.

6. RETURN OF MATERIALS

Upon the written request of the Disclosing Party, or upon termination of this
Agreement, the Receiving Party shall promptly return or destroy all documents and
other tangible materials representing Confidential Information and all copies thereof.

7. NO LICENSE

Nothing in this Agreement is intended to grant any rights to the Receiving Party
under any patent, copyright, trade secret, or other intellectual property right of
the Disclosing Party, nor shall this Agreement grant the Receiving Party any rights
in or to the Confidential Information except as expressly set forth herein.

8. GOVERNING LAW

This Agreement shall be governed by and construed in accordance with the laws of
the State of Delaware, without regard to its conflict of laws principles.

9. MISCELLANEOUS

9.1 This Agreement constitutes the entire agreement between the parties with respect
to the subject matter hereof and supersedes all prior agreements and understandings,
whether written or oral, relating to such subject matter.

9.2 This Agreement may not be amended except by a written instrument signed by both
parties.

9.3 If any provision of this Agreement is found to be invalid or unenforceable, the
remaining provisions shall remain in full force and effect.

IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.
""",

    # Template for PDF/DOCX: Technical report
    """QUARTERLY PERFORMANCE REPORT — Q3 2025
    Agentic Chunking System Evaluation

EXECUTIVE SUMMARY

This report presents the performance evaluation of our agentic chunking system
deployed across five production RAG pipelines serving a total of 2.3 million
documents. Over Q3 2025, the system processed 847,000 new documents using
automated strategy selection.

KEY METRICS

The agentic chunking system achieved significant improvements over the previous
fixed-size baseline:

| Metric | Baseline (Fixed) | Agentic | Improvement |
|--------|-----------------|---------|-------------|
| Hit Rate @10 | 78.3% | 94.1% | +20.2% |
| MRR | 0.62 | 0.86 | +38.7% |
| NDCG @10 | 0.71 | 0.89 | +25.4% |
| Answer Faithfulness | 82.1% | 93.7% | +14.1% |
| Avg Query Latency | 340ms | 285ms | -16.2% |
| Cost per 1K Queries | $4.20 | $3.85 | -8.3% |

STRATEGY DISTRIBUTION

The AI agent distributed chunking strategies as follows across the document corpus:

- Document-Based (Markdown/HTML): 42% of documents
- Recursive Chunking: 28% of documents
- Semantic Chunking: 18% of documents
- LLM-Based Chunking: 7% of documents
- Fixed-Size Chunking: 5% of documents

SECTION 1: METHODOLOGY

1.1 Test Dataset

We curated a test dataset of 10,000 queries across 50 domains, with human-annotated
relevance judgments. Each query was paired with known relevant documents to compute
retrieval metrics (hit rate, MRR, NDCG) and generation metrics (faithfulness,
relevance, completeness).

1.2 Evaluation Protocol

For each query, the system:
1. Retrieved top-20 chunks from the vector database
2. Re-ranked using a cross-encoder
3. Generated an answer using GPT-4o with the top-5 chunks
4. Human evaluators scored answers on a 1-5 Likert scale

SECTION 2: DETAILED ANALYSIS

2.1 Performance by Document Type

| Document Type | Hit Rate | MRR | Preferred Strategy |
|--------------|----------|-----|-------------------|
| Markdown | 96.2% | 0.91 | Document-Based |
| HTML | 94.8% | 0.88 | Document-Based |
| PDF (Text) | 91.3% | 0.83 | Semantic |
| PDF (Scanned) | 85.7% | 0.76 | Recursive (post-OCR) |
| Python Code | 97.1% | 0.93 | Document-Based (AST) |
| TypeScript Code | 96.5% | 0.92 | Document-Based (tree-sitter) |
| DOCX | 92.4% | 0.85 | Recursive |

2.2 Agent Decision Accuracy

We audited 1,000 random agent decisions against human expert judgment:

- Agent agreed with human expert: 91.3% of cases
- Agent chose a better strategy than human: 4.2% of cases
- Agent chose a worse strategy than human: 4.5% of cases

The most common misclassification was applying recursive chunking to documents
that would benefit more from semantic chunking (accounting for 3.1% of errors).

SECTION 3: COST ANALYSIS

3.1 Processing Costs

Average cost per document processed:
- Fixed-Size: $0.0002
- Recursive: $0.0003
- Document-Based: $0.0004
- Semantic: $0.008 (embedding API calls)
- LLM-Based: $0.045 (LLM API calls)
- Agent Decision: $0.003

3.2 Cost-Benefit Ratio

Documents routed to LLM-based chunking (7% of corpus) accounted for 41% of total
processing cost but delivered a 22% improvement in retrieval quality for those
documents compared to the next-best strategy. This represents a favorable ROI
for high-value, complex documents.

SECTION 4: RECOMMENDATIONS

Based on Q3 findings, we recommend:

1. Increase the threshold for LLM-based chunking to target only documents with
   estimated retrieval quality below 85% with other strategies.

2. Add a "confidence threshold" to the agent: if confidence < 70%, fall back to
   recursive chunking rather than risking a poor strategy choice.

3. Implement chunk caching for post-chunking workflows to reduce latency on
   frequently accessed documents by an estimated 40%.

4. Expand document format support to include Jupyter notebooks (.ipynb) and
   JSON schema documents, which currently default to recursive chunking.

CONCLUSION

The agentic chunking system has demonstrated substantial improvements across all
key metrics while reducing average query latency and cost. The AI agent's strategy
selection aligns with human expert judgment in 91.3% of cases, validating the
approach for production deployment.
""",
]


# ============================================================================
# Generator
# ============================================================================

@dataclass
class SyntheticDocument:
    """A generated synthetic document with metadata."""
    content: str
    filename: str
    format: str
    template_id: int
    estimated_tokens: int


class SyntheticDataGenerator:
    """
    Generates synthetic documents across multiple formats for testing
    the Agentic Chunking pipeline.
    """

    def __init__(self, output_dir: str = "data/input", seed: int = 42):
        self.output_dir = Path(output_dir)
        random.seed(seed)

    def generate_all(self) -> List[SyntheticDocument]:
        """Generate all synthetic documents and save them to disk."""
        docs: List[SyntheticDocument] = []

        # Markdown documents
        for i, template in enumerate(MARKDOWN_TEMPLATES):
            doc = self._create_document(template, f"doc_{i+1:02d}.md", "markdown", i)
            docs.append(doc)

        # HTML documents
        for i, template in enumerate(HTML_TEMPLATES):
            doc = self._create_document(template, f"doc_{i+1:02d}.html", "html", i)
            docs.append(doc)

        # Code documents
        for i, template in enumerate(CODE_TEMPLATES):
            doc = self._create_document(template, f"doc_{i+1:02d}.py", "code", i)
            docs.append(doc)

        # Plain text (for PDF/DOCX simulation)
        for i, template in enumerate(TEXT_TEMPLATES):
            # Save as .txt (will be converted to PDF/DOCX in preprocessing)
            doc = self._create_document(template, f"doc_{i+1:02d}.txt", "text", i)
            docs.append(doc)

        # Also save text templates directly as markdown-like for more variety
        extra_md = [
            ("legal_nda.md", TEXT_TEMPLATES[0]),
            ("quarterly_report.md", TEXT_TEMPLATES[1]),
        ]
        for filename, content in extra_md:
            doc = self._create_document(content, filename, "markdown", 99)
            docs.append(doc)

        self._save_documents(docs)
        return docs

    def _create_document(
        self, content: str, filename: str, format_type: str, template_id: int
    ) -> SyntheticDocument:
        from src.utils.helpers import count_tokens
        return SyntheticDocument(
            content=content,
            filename=filename,
            format=format_type,
            template_id=template_id,
            estimated_tokens=count_tokens(content),
        )

    def _save_documents(self, docs: List[SyntheticDocument]):
        """Persist all generated documents to the data/input directory."""
        format_dirs = {
            "markdown": self.output_dir / "markdown",
            "html": self.output_dir / "html",
            "code": self.output_dir / "code",
            "text": self.output_dir / "pdf",  # txt files go to pdf dir for conversion
        }

        for doc in docs:
            target_dir = format_dirs.get(doc.format, self.output_dir / "misc")
            target_dir.mkdir(parents=True, exist_ok=True)
            filepath = target_dir / doc.filename
            filepath.write_text(doc.content, encoding="utf-8")

        print(f"\n✓ Generated {len(docs)} synthetic documents:")
        for fmt in format_dirs:
            count = sum(1 for d in docs if d.format == fmt or (fmt == "pdf" and d.format == "text"))
            if count > 0:
                print(f"  • {fmt}: {count} documents")


# ============================================================================
# CLI Entry Point
# ============================================================================

if __name__ == "__main__":
    gen = SyntheticDataGenerator()
    gen.generate_all()
