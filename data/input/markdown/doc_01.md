# Getting Started with Vector Databases for RAG Applications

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
docker run -d -p 8080:8080 --name weaviate \
  -e AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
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
