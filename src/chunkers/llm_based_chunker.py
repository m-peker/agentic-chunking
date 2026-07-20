"""
LLM-Based Chunking

Uses a Large Language Model (GPT-4o) to intelligently split text into semantically
coherent chunks. The LLM can identify propositions, summarize sections, and
highlight key points — producing the highest-quality chunks of any strategy.

This is the most powerful (and most expensive) chunking approach. The LLM:
1. Reads the entire document
2. Identifies natural topic boundaries
3. Optionally generates summaries/metadata for each chunk
4. Returns chunks that preserve complete ideas

Best for:
- High-value, complex documents (legal contracts, research papers, compliance docs)
- When retrieval quality is critical and budget is flexible
- Documents with nuanced arguments requiring deep understanding

Trade-offs:
+ Highest semantic coherence
+ Can generate summaries and enrich metadata
- Expensive (API costs per document)
- Slower than rule-based methods
- Requires careful prompt engineering
"""

import json
import os
from typing import List, Dict, Any, Optional

from src.chunkers.base_chunker import BaseChunker, Chunk
from src.utils.helpers import count_tokens, truncate_by_tokens


class LLMBasedChunker(BaseChunker):
    """
    Uses an LLM to intelligently chunk documents with semantic understanding.

    Args:
        model: OpenAI model for chunking decisions (default: gpt-4o).
        generate_summaries: If True, the LLM adds a summary to each chunk's metadata.
        max_input_tokens: Maximum tokens to send to the LLM.
        temperature: LLM temperature for creative boundary decisions.
        chunk_size_target: Target size for each chunk in tokens (guide for LLM).
    """

    CHUNKING_PROMPT = """You are an expert document chunking system for RAG (Retrieval-Augmented Generation) pipelines.

Your task is to split the following document into semantically coherent chunks. Each chunk should:
1. Contain a COMPLETE idea or topic — never split mid-thought
2. Be self-contained — a reader should understand the chunk without seeing the rest
3. Be appropriately sized — neither too short (fragments) nor too long (multiple topics)
4. Preserve the author's logical flow and argument structure

Target chunk size: approximately {target_size} tokens per chunk.

Document format: {doc_format}

For each chunk, provide:
- "chunk_text": The exact text of the chunk
- "summary": A one-sentence summary of what this chunk covers (max 15 words)
- "topic": The main topic or section this chunk belongs to

Return your answer as a JSON object with a "chunks" array:

```json
{{
  "chunks": [
    {{
      "chunk_text": "exact text of chunk 1...",
      "summary": "One-sentence summary",
      "topic": "Topic name"
    }},
    ...
  ]
}}
```

IMPORTANT: 
- The chunk_text MUST be exact text from the document — do not paraphrase or rewrite.
- Every sentence in the document must appear in exactly one chunk.
- Preserve formatting (headings, lists, code blocks) within chunks.
- Order chunks in the same sequence as the original document.

DOCUMENT TO CHUNK:
---
{document}
---

Now output ONLY the JSON (no other text):"""

    def __init__(
        self,
        model: str = "gpt-4o",
        generate_summaries: bool = True,
        max_input_tokens: int = 8000,
        temperature: float = 0.1,
        chunk_size_target: int = 500,
    ):
        self.model = model
        self.generate_summaries = generate_summaries
        self.max_input_tokens = max_input_tokens
        self.temperature = temperature
        self.chunk_size_target = chunk_size_target

    @property
    def strategy_name(self) -> str:
        return f"LLM-Based ({self.model})"

    @property
    def strategy_description(self) -> str:
        return (
            f"Uses {self.model} to intelligently chunk documents with "
            f"semantic understanding. {'Generates summaries.' if self.generate_summaries else ''}"
        )

    def chunk(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        md = metadata or {}
        doc_format = md.get("format", "text")

        # Truncate if needed to fit within LLM context window
        prompt_limit = self.max_input_tokens - count_tokens(self.CHUNKING_PROMPT) - 500
        text_for_llm = truncate_by_tokens(text, prompt_limit, self.model)

        # Build the prompt
        prompt = self.CHUNKING_PROMPT.format(
            target_size=self.chunk_size_target,
            doc_format=doc_format,
            document=text_for_llm,
        )

        # Call the LLM
        try:
            result = self._call_llm(prompt)
            return self._parse_llm_response(result, md)
        except Exception as e:
            print(f"  ⚠ LLM chunking failed: {e}. Falling back to recursive chunking.")
            return self._fallback_chunking(text, md)

    def _call_llm(self, prompt: str) -> str:
        """Call the OpenAI API with the chunking prompt."""
        from openai import OpenAI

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
            temperature=self.temperature,
            max_tokens=4000,
        )

        return response.choices[0].message.content or ""

    def _parse_llm_response(
        self, response: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Parse the LLM's JSON response into Chunk objects."""
        # Extract JSON from the response (handle markdown code blocks)
        json_str = response.strip()

        # Remove markdown code fences if present
        if json_str.startswith("```"):
            lines = json_str.split("\n")
            # Remove first and last lines (```json and ```)
            json_str = "\n".join(lines[1:-1])

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # Try to fix common LLM JSON issues
            import re
            match = re.search(r'"chunks"\s*:\s*\[', json_str)
            if match:
                # Extract just the chunks array
                start = match.start()
                depth = 0
                end = start
                for i in range(start, len(json_str)):
                    if json_str[i] == "[":
                        depth += 1
                    elif json_str[i] == "]":
                        depth -= 1
                        if depth == 0:
                            end = i + 1
                            break
                try:
                    data = json.loads("{" + json_str[start:end] + "}")
                except json.JSONDecodeError:
                    raise ValueError(f"Could not parse LLM response as JSON: {json_str[:200]}...")
            else:
                raise ValueError(f"Could not parse LLM response as JSON: {json_str[:200]}...")

        chunks_data = data.get("chunks", [])
        if not chunks_data:
            raise ValueError("LLM returned empty chunks array.")

        chunks = []
        for i, cd in enumerate(chunks_data):
            chunk_text = cd.get("chunk_text", "")
            if not chunk_text.strip():
                continue

            chunk_md = {
                **metadata,
                "strategy": self.strategy_name,
            }

            if self.generate_summaries:
                chunk_md["llm_summary"] = cd.get("summary", "")
                chunk_md["llm_topic"] = cd.get("topic", "")

            chunks.append(Chunk(
                text=chunk_text,
                metadata=chunk_md,
                chunk_index=i,
            ))

        return chunks

    def _fallback_chunking(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Graceful fallback to recursive chunking if LLM call fails."""
        from src.chunkers.recursive_chunker import RecursiveChunker
        fallback = RecursiveChunker(max_chunk_size=self.chunk_size_target * 4)
        chunks = fallback.chunk(text, metadata)
        for c in chunks:
            c.metadata["strategy"] = f"{self.strategy_name} (fallback: recursive)"
            c.metadata["fallback_reason"] = "LLM call failed"
        return chunks
