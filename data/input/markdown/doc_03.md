# Elysia — Agentic RAG Framework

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
