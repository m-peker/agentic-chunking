QUARTERLY PERFORMANCE REPORT — Q3 2025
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
