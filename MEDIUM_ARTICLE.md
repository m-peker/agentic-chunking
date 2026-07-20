# 🦾 Agentic Chunking: Let an AI Agent Decide How to Split Your Documents for RAG

## Why your RAG pipeline's #1 problem isn't the vector database — it's how you cut the data

---

Most teams building RAG (Retrieval-Augmented Generation) pipelines obsess over vector databases, embedding models, and re-rankers. But after months of building these systems, I've learned one uncomfortable truth:

> **Even a perfect retriever fails if it's searching over poorly chunked data.**

The chunking strategy you choose — where you cut the document, how large each piece is, whether you preserve semantic boundaries — has more impact on retrieval quality than any other single decision. Yet most teams pick one strategy at the start and never revisit it.

What if an AI agent could decide the best chunking strategy **per document**?

That's exactly what we built. Here's the full story.

![Agentic Chunking Overview](images/agentic_chunking.png)

---

## The Problem: One Size Doesn't Fit All

Imagine you're building a RAG system that needs to handle:

- **Markdown tutorials** with clear `# headings` and code blocks
- **HTML documentation pages** with `<section>` tags
- **Python source code** with functions and classes
- **Legal contracts** in plain `.txt` — dense, unstructured, nuanced
- **Quarterly reports** with tables, bullet points, and mixed formatting

Would you use the same chunking strategy for all of them?

Of course not. A Markdown file should be split by headings. Code should be split by functions. A legal contract might need semantic chunking to preserve clauses.

But most RAG pipelines use **one chunker for everything** — usually fixed-size with overlap. It's simple, but it's wrong for 80% of real-world documents.

---

## The Solution: Agentic Chunking

**Agentic Chunking** flips the script. Instead of the developer choosing a strategy upfront, an AI agent inspects each document and decides:

1. *What format is this?*
2. *How dense and structured is the content?*
3. *Which chunking strategy will preserve the most meaning?*

The agent picks from a toolbox of strategies:

| Strategy | How It Works | Best For |
|:---|:---|:---|
| **Fixed-Size** | Split every N tokens with overlap | Quick baselines, simple docs |
| **Recursive** | Split by `\n\n` → `\n` → `. ` → ` ` | Articles, unstructured text |
| **Document-Based** | Split by headings, HTML tags, code functions | Markdown, HTML, source code |
| **Semantic** | Embed sentences, split at topic boundaries | Dense, complex documents |
| **LLM-Based** | Ask GPT-4o to identify propositions | High-value critical documents |

---

## Architecture: Two-Tier Decision System

The agent doesn't blindly call GPT-4o for every document. That would be slow and expensive. Instead, it uses a **two-tier system**:

```mermaid
graph TD
    A[📄 Document] --> B[Heuristic Analysis]
    B --> C{Confidence ≥ 85%?}
    C -->|Yes ✅| D[Use Heuristic — 1ms, $0]
    C -->|No ❌| E[Ask GPT-4o — 5s, ~$0.003]
    D --> F[Chunk & Evaluate]
    E --> F
```

**Tier 1 — Heuristic (always runs first):** Fast rule-based analysis that checks format, heading count, paragraph structure, and content density. If it's confident enough (≥85%), the decision is final. Zero API cost, sub-millisecond latency.

**Tier 2 — GPT-4o (on-demand fallback):** Activated only when the heuristic isn't sure. The LLM reads the document preview and returns a structured JSON decision with reasoning and alternative strategies.

This means **8 out of 11 documents in our tests never touched the LLM** — the heuristic was good enough. The LLM only stepped in for the genuinely ambiguous cases where it could make a real difference.

---

## Real Benchmarks: Does It Actually Work?

We tested on **11 synthetic documents** (Markdown, HTML, Python code, plain text) totaling **11,839 tokens**. Each document was chunked in both modes and scored on 5 quality dimensions: semantic coherence, boundary quality, size consistency, overlap quality, and metadata richness.

### Heuristic vs LLM

| Metric | Heuristic | GPT-4o | Improvement |
|:---|---:|---:|:---|
| **Avg Quality Score** | 77.5 | **81.0** | **+4.5%** |
| Total Chunks | 37 | 29 | **-22%** (fewer, better) |
| Strategy Distribution | 8 doc-based, 3 recursive | 10 doc-based, 1 recursive | More precise |

### Where the LLM Earned Its Keep

The LLM changed the strategy on 2 documents — and those changes were dramatic:

| Document | Heuristic Decision | Heuristic Score | LLM Decision | LLM Score | Gain |
|:---|:---|:---|:---|:---|:---|
| `legal_nda.md` | recursive | 66.9 | document_based | 89.4 | **+22.5** 🚀 |
| `quarterly_report.txt` | recursive | 70.3 | document_based | 86.8 | **+16.5** 🚀 |

**What happened?** The heuristic saw `.md` and `.txt` extensions and defaulted to recursive chunking — missing that both documents contained rich structural elements (headings, tables, numbered clauses). GPT-4o read the actual content and recognized the structure.

> **Takeaway:** A single LLM call turned a C-grade chunking result into an A-grade one. That's the power of agentic decision-making.

### Cost Breakdown

| Mode | LLM Calls | Avg Latency | Cost |
|:---|---:|---:|:---|
| Heuristic | 0 / 11 docs | ~1.5ms | $0 |
| GPT-4o | 3 / 11 docs | ~3s (those 3), ~1.5ms (rest) | ~$0.01 total |

---

## Code Deep-Dive: The Strategy Selector

Here's the core of the agent — the heuristic that runs in under a millisecond:

```python
def select_strategy_heuristic(profile: DocumentProfile) -> StrategyDecision:
    # Code → always document-based (functions/classes are natural boundaries)
    if profile.format == "code":
        return StrategyDecision(
            strategy=ChunkingStrategy.DOCUMENT_BASED,
            confidence=0.95,
            reasoning="Functions and classes provide well-defined logical boundaries."
        )

    # Markdown with headings → split by heading sections
    if profile.format == "markdown" and profile.heading_count >= 2:
        return StrategyDecision(
            strategy=ChunkingStrategy.DOCUMENT_BASED,
            confidence=0.90,
            reasoning=f"Markdown with {profile.heading_count} headings."
        )

    # Dense, complex text → semantic chunking
    if profile.content_density == "high" and profile.estimated_tokens > 1000:
        return StrategyDecision(
            strategy=ChunkingStrategy.SEMANTIC,
            confidence=0.78,
            reasoning="High-density content benefits from embedding-based topic detection."
        )

    # Default: recursive for structured but not code/markdown content
    return StrategyDecision(
        strategy=ChunkingStrategy.RECURSIVE,
        confidence=0.75,
        reasoning="Solid default that respects paragraph and sentence boundaries."
    )
```

And when the heuristic isn't confident enough, the LLM takes over with this prompt:

```python
STRATEGY_SELECTION_PROMPT = """You are an expert AI agent specializing in document
chunking for RAG pipelines. Analyze this document and select the OPTIMAL strategy.

## Available Strategies
1. fixed_size — Split into N tokens with overlap
2. recursive — Split using prioritized separators
3. document_based — Split by format-specific elements (headings, tags, functions)
4. semantic — Split at topic boundaries using embedding similarity
5. llm_based — Use an LLM to identify propositions

## Document Profile
- Format: {format}
- Size: {char_count} characters (~{tokens} tokens)
- Headings: {heading_count}
- Content density: {density}
- Structural score: {structure_score}/1.0

Return JSON: {"strategy": "...", "confidence": 0.0-1.0, "reasoning": "..."}"""
```

---

## Key Lessons Learned

### 1. Heuristic gets you 80% of the way

For well-structured formats (Markdown, HTML, code), the rule-based heuristic is nearly perfect. Don't over-engineer — save the LLM for the hard cases.

### 2. The LLM earns its cost on ambiguous documents

The 3 LLM calls cost ~$0.01 total and improved the average score by 3.5 points. On a per-document basis, the two corrected decisions improved quality by **19.5 points on average**. That's an incredible ROI.

### 3. Fewer chunks ≠ worse

The LLM produced 29 chunks vs 37 from the heuristic — 22% fewer. But quality went up. This reinforces the idea that **chunk quality matters more than chunk quantity**.

### 4. The confidence threshold is the key hyperparameter

Set it too high (95%) and you never use the LLM. Set it too low (50%) and you burn money on obvious decisions. Our 85% threshold hit the sweet spot: 8/11 heuristic, 3/11 LLM.

---

## Try It Yourself

The full project is open-source and runs in two modes:

```bash
# Clone and set up
git clone https://github.com/m-peker/agentic-chunking
cd agentic-chunking
python -m venv venv
pip install -r requirements.txt

# Heuristic mode (free, no API key)
python src/main.py --generate --evaluate

# LLM mode (set OPENAI_API_KEY in .env first)
python src/main.py --generate --evaluate --use-llm

# Interactive exploration
python -m jupyter notebook notebooks/01_agentic_chunking_demo.ipynb
```

---

## What's Next?

Agentic Chunking is just the beginning. The same principle — *let an AI agent adapt to the data, not the other way around* — applies to many RAG components:

- **Agentic embedding**: Choose the embedding model per document type
- **Agentic retrieval**: Hybrid search with dynamic alpha weighting
- **Agentic indexing**: Decide whether to use hierarchical or flat indexing

As AI systems evolve from simple RAG setups to long-running autonomous agents, these adaptive, context-aware decisions become foundational for memory, reasoning, and cost efficiency.

---

## References

- [Weaviate Blog: Chunking Strategies to Improve LLM RAG Pipeline Performance](https://weaviate.io/blog/chunking-strategies-for-rag)
- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)
- [LlamaIndex Node Parsers](https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/)

---

*If you found this useful, follow me for more content on RAG pipelines, AI agents, and production ML engineering. The full code is available on GitHub.* 🦾
