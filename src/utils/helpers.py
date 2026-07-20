"""
Shared utility functions for the Agentic Chunking pipeline.
"""

import os
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
from dataclasses import dataclass, field, asdict

import tiktoken
from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ChunkingConfig:
    """Global configuration for the chunking pipeline."""
    chunk_size: int = 512
    chunk_overlap: int = 50
    agent_model: str = "gpt-4o"
    embedding_model: str = "text-embedding-3-small"
    min_chunk_size: int = 50
    max_chunk_size: int = 2000
    openai_api_key: Optional[str] = None

    def __post_init__(self):
        self.openai_api_key = self.openai_api_key or os.getenv("OPENAI_API_KEY")
        self.agent_model = self.agent_model or os.getenv("AGENT_MODEL", "gpt-4o")
        self.embedding_model = self.embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------

def count_tokens(text: str, model: str = "gpt-4o") -> int:
    """Count the number of tokens in a given text."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def truncate_by_tokens(text: str, max_tokens: int, model: str = "gpt-4o") -> str:
    """Truncate text to fit within a maximum token count."""
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    if len(tokens) <= max_tokens:
        return text
    return encoding.decode(tokens[:max_tokens])


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------

def read_file(filepath: str) -> str:
    """Read file content with encoding detection."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    # Try common encodings
    for enc in ["utf-8", "utf-16", "latin-1", "cp1252"]:
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def write_json(data: Any, filepath: str, indent: int = 2):
    """Write data as JSON to a file."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)


def generate_document_id(content: str) -> str:
    """Generate a unique hash-based ID for a document."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Logging & Display
# ---------------------------------------------------------------------------

def pretty_print_chunks(chunks: list, max_display: int = 3):
    """Display a preview of chunking results using Rich if available."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel

        console = Console()
        console.print(Panel.fit(
            f"[bold green]✓ Total Chunks: {len(chunks)}[/bold green]",
            title="Chunking Results"
        ))

        table = Table(title="Chunk Preview", show_lines=True)
        table.add_column("#", style="cyan", width=4)
        table.add_column("Tokens", style="magenta", width=8)
        table.add_column("Preview", style="white")

        for i, chunk in enumerate(chunks[:max_display]):
            text = chunk if isinstance(chunk, str) else chunk.get("text", str(chunk))
            tokens = count_tokens(text)
            preview = text[:200].replace("\n", " ") + ("..." if len(text) > 200 else "")
            table.add_row(str(i + 1), str(tokens), preview)

        if len(chunks) > max_display:
            table.add_row("...", "...", f"... and {len(chunks) - max_display} more chunks")

        console.print(table)
    except ImportError:
        print(f"\n✓ Generated {len(chunks)} chunks\n")
        for i, chunk in enumerate(chunks[:max_display]):
            text = chunk if isinstance(chunk, str) else chunk.get("text", str(chunk))
            print(f"  [{i+1}] ({count_tokens(text)} tokens): {text[:150]}...")


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def ensure_dir(path: str):
    """Ensure a directory exists."""
    Path(path).mkdir(parents=True, exist_ok=True)
