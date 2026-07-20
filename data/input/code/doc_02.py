/**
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
    const words = text.split(/\s+/);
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
  private readonly separators = ["\n\n", "\n", ". ", " "];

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
    const headerRegex = /^#{1,6}\s+.+$/gm;
    const lines = text.split("\n");
    const chunks: Chunk[] = [];
    let currentChunk: string[] = [];

    for (const line of lines) {
      if (headerRegex.test(line)) {
        if (currentChunk.length > 0) {
          const chunkText = currentChunk.join("\n").trim();
          if (chunkText) {
            chunks.push({
              text: chunkText,
              metadata: {
                ...metadata,
                strategy: this.name,
                chunkIndex: chunks.length,
                tokenCount: estimateTokenCount(chunkText),
                section: currentChunk[0].replace(/^#+\s*/, ""),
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
      const chunkText = currentChunk.join("\n").trim();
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
  const hasHeaders = /^#{1,6}\s+/m.test(text);
  const hasParagraphs = text.includes("\n\n");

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
