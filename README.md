# Agentic Chunking — AI-Powered Document Chunking for RAG Pipelines

> **"Let an AI agent decide the optimal chunking strategy for each document, not the developer."**

A production-grade implementation of **Agentic Chunking**, where an AI agent dynamically inspects each document's structure, content density, and format to select the best chunking strategy — just like a senior ML engineer would.

![Agentic Chunking Overview](images/agentic_chunking.png)

> 📖 **Based on:** [Weaviate Blog — Chunking Strategies to Improve LLM RAG Pipeline Performance](https://weaviate.io/blog/chunking-strategies-for-rag)

---

## 🧠 Core Concept

Traditional RAG pipelines use a single chunking strategy for all documents. **Agentic Chunking** flips this: an AI agent analyzes every document and answers:

1. *What format is this?* (Markdown, HTML, PDF, Code, DOCX)
2. *How dense/complex is the content?*
3. *Which strategy preserves the most semantic meaning?*

The agent then routes the document to the optimal chunker:
- **Fixed-Size Chunking** — Simple, fast, baseline
- **Recursive Chunking** — Structure-aware with separator priority
- **Document-Based Chunking** — Splits by format-specific elements (headings, tags, functions)
- **Semantic Chunking** — Embedding-based topic boundary detection
- **LLM-Based Chunking** — Uses an LLM to identify propositions & generate summaries

---

## 📁 Project Structure

```
AgenticChunking/
├── src/
│   ├── agent/                  # AI Agent: strategy selection & orchestration
│   │   ├── chunking_agent.py   # Main agent class
│   │   └── strategy_selector.py # LLM-powered strategy decision
│   ├── chunkers/               # All chunking strategy implementations
│   │   ├── base_chunker.py     # Abstract base
│   │   ├── fixed_size_chunker.py
│   │   ├── recursive_chunker.py
│   │   ├── document_based_chunker.py
│   │   ├── semantic_chunker.py
│   │   └── llm_based_chunker.py
│   ├── document_loaders/       # Multi-format document readers
│   │   ├── loader.py           # Unified loader factory
│   │   └── preprocessors.py    # PDF OCR, DOCX extraction, etc.
│   ├── evaluators/             # Chunk quality scoring
│   │   └── chunk_evaluator.py
│   ├── synthetic_data/         # Generate test documents
│   │   └── generator.py
│   └── utils/
│       └── helpers.py
├── data/
│   ├── input/                  # Place input documents here
│   └── output/                 # Chunked results
├── notebooks/
│   └── 01_agentic_chunking_demo.ipynb
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Create Virtual Environment & Install

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
pip install -r requirements.txt
```

### 2. Set Up API Key (optional — heuristic mode works without it)

```bash
copy .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Generate Synthetic Data & Run

```bash
# Heuristic mode (fast, free, no API key needed)
python src/main.py --generate --evaluate

# LLM mode (GPT-4o powered decisions)
python src/main.py --generate --evaluate --use-llm
```

Or explore interactively:

```bash
python -m jupyter notebook notebooks/01_agentic_chunking_demo.ipynb
```

---

## 🎯 Supported Document Types

| Format | Loader | Best Strategy (auto-detected) |
|--------|--------|-------------------------------|
| Markdown (`.md`) | `markdown` | Document-Based (by headings) |
| HTML (`.html`) | `beautifulsoup4` | Document-Based (by tags) |
| Python/JS/TS (`.py`, `.js`, `.ts`) | `ast` / `tree-sitter` | Document-Based (by functions/classes) |
| PDF (`.pdf`) | `pymupdf` + OCR | Semantic or Recursive |
| DOCX (`.docx`) | `python-docx` | Recursive or Semantic |

---

## 🔬 How the Agent Works

The agent uses a **two-tier decision system**:

1. **Heuristic Layer** (always runs first): Analyzes format, structure, density, and headings. Returns a confidence score. If confidence ≥ 85%, the decision is used immediately — **no LLM call, zero cost**.
2. **LLM Layer** (GPT-4o, on-demand): Activated only when heuristic confidence < 85%. The LLM reads the document preview and returns a more nuanced strategy decision with reasoning.

```mermaid
graph TD
    A[Input Document] --> B{Document Loader}
    B --> C[Extract Text + Metadata]
    C --> D[Heuristic Analysis]
    D --> E{Confidence ≥ 85%?}
    E -->|Yes| F[Use Heuristic Decision]
    E -->|No| G[Ask GPT-4o]
    F --> H[Route to Chunker]
    G --> H
    H --> I[Fixed-Size]
    H --> J[Recursive]
    H --> K[Document-Based]
    H --> L[Semantic]
    H --> M[LLM-Based]
    I & J & K & L & M --> N[Enrich with Metadata]
    N --> O[Output + Evaluate]
```

### Strategy Selection Logic (Heuristic)

| Condition | Strategy | Typical Confidence |
|:---|:---|:---|
| Format is `code` | `document_based` | 95% |
| Format is `markdown` with ≥2 headings | `document_based` | 90% |
| Format is `html` | `document_based` | 88% |
| High density, >1000 tokens | `semantic` | 78% |
| >500 tokens, unstructured | `recursive` | 75% |
| Short/simple | `fixed_size` | 70% |

---

## 📊 Evaluation Metrics

The evaluator scores chunks on:

- **Semantic Coherence** (35%) — Does each chunk contain a complete idea?
- **Boundary Quality** (30%) — Are splits at logical breakpoints?
- **Size Consistency** (20%) — Are chunks reasonably sized?
- **Overlap Quality** (5%) — Is overlap used effectively?
- **Metadata Richness** (10%) — Are chunks well-annotated?

---

## 📈 Benchmarks (11 synthetic documents, 11,839 tokens)

### Heuristic vs LLM (GPT-4o)

| Metric | Heuristic Mode | LLM Mode (GPT-4o) | Improvement |
|:---|---:|---:|:---|
| **Average Quality Score** | 77.5 / 100 | **81.0 / 100** | **+4.5%** |
| Total Chunks | 37 | 29 | -22% fewer |
| `document_based` selections | 8 docs | 10 docs | — |
| `recursive` selections | 3 docs | 1 doc | — |

### LLM's Key Wins — Where the Agent Made the Difference

The LLM corrected the heuristic's strategy choice on 2 documents with dramatic impact:

| Document | Heuristic | LLM Decision | Quality Gain |
|:---|:---|:---|:---|
| `legal_nda.md` | recursive → **66.9** | document_based → **89.4** | **+22.5** 🚀 |
| `doc_02.txt` (report) | recursive → **70.3** | document_based → **86.8** | **+16.5** 🚀 |

> **Why?** Both documents contained Markdown headings and tables that the heuristic missed because of `.md`/`.txt` format ambiguity. The LLM read the actual content and correctly chose `document_based`.

### Cost Efficiency

The LLM only activates when heuristic confidence drops below **85%**:

| Mode | Docs via LLM | Avg Latency per Doc |
|:---|:---|:---|
| Heuristic | 0 / 11 | ~1.5ms |
| LLM (GPT-4o) | 3 / 11 | ~3,000ms (LLM docs), ~1.5ms (heuristic docs) |

> **Smart cost management**: 8 out of 11 documents didn't need the LLM — the heuristic was confident enough. The LLM is only called when it can actually make a difference.

---

## 🛠 Tech Stack

- **LLM**: OpenAI GPT-4o (strategy decisions) + embedding models
- **Vector Store**: Weaviate (optional, for retrieval testing)
- **Libraries**: LangChain, LlamaIndex, scikit-learn, pymupdf, python-docx

---

## 📚 Further Reading

- [Weaviate Blog: Chunking Strategies to Improve LLM RAG Pipeline Performance](https://weaviate.io/blog/chunking-strategies-for-rag)
- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)
- [LlamaIndex Node Parsers](https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/)

---

*Built as an educational, senior-level reference implementation of agentic chunking for RAG pipelines.*
