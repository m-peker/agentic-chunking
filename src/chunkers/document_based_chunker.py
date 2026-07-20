"""
Document-Based Chunking

Uses the intrinsic structure of a document to determine chunk boundaries.
Instead of generic separators, it parses format-specific elements:

- Markdown: Split by headings (#, ##, ###, ...)
- HTML: Split by semantic tags (<section>, <article>, <div>)
- Code: Split by functions, classes, methods
- PDF/DOCX: Split by headers and sections (after preprocessing)

Best for:
- Highly structured documents (Markdown, HTML, source code, etc.)
- When document format already defines logical separations

Trade-offs:
+ Respects the author's intended structure
+ Chunks align with semantic sections
- Requires format-specific parsing logic
- May produce uneven chunk sizes (some sections are very long)
"""

import re
from typing import List, Dict, Any, Optional
from enum import Enum

from src.chunkers.base_chunker import BaseChunker, Chunk


class DocFormat(Enum):
    MARKDOWN = "markdown"
    HTML = "html"
    CODE = "code"
    TEXT = "text"


class DocumentBasedChunker(BaseChunker):
    """
    Chunks documents based on their format-specific structure.

    Args:
        format: Document format hint ("markdown", "html", "code", "text").
        max_section_size: If a section exceeds this, fall back to recursive splitting.
        extract_metadata: Whether to extract section titles, class/function names, etc.
    """

    def __init__(
        self,
        format: str = "markdown",
        max_section_size: int = 2000,
        extract_metadata: bool = True,
    ):
        self.format = format
        self.max_section_size = max_section_size
        self.extract_metadata = extract_metadata

    @property
    def strategy_name(self) -> str:
        return f"Document-Based ({self.format.title()})"

    @property
    def strategy_description(self) -> str:
        return (
            f"Splits {self.format} documents by their format-specific "
            f"structural elements (headings, tags, functions, etc.)."
        )

    def chunk(
        self, text: str, metadata: Optional[Dict[str, Any]] = None
    ) -> List[Chunk]:
        md = metadata or {}
        md["format"] = self.format

        if self.format == "markdown":
            return self._chunk_markdown(text, md)
        elif self.format == "html":
            return self._chunk_html(text, md)
        elif self.format == "code":
            return self._chunk_code(text, md)
        else:
            return self._chunk_text(text, md)

    # ------------------------------------------------------------------
    # Markdown Chunking
    # ------------------------------------------------------------------

    def _chunk_markdown(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Split Markdown by headings (h1-h6)."""
        header_pattern = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
        lines = text.split("\n")
        chunks: List[Chunk] = []
        current_lines: List[str] = []
        current_heading: Optional[str] = None

        for line in lines:
            match = header_pattern.match(line)
            if match:
                # Save previous section
                if current_lines:
                    chunk_text = "\n".join(current_lines).strip()
                    if chunk_text:
                        chunks.extend(self._maybe_split_large_section(
                            chunk_text, metadata, current_heading, len(chunks)
                        ))
                # Start new section
                current_lines = [line]
                current_heading = match.group(2).strip()
            else:
                current_lines.append(line)

        # Final section
        if current_lines:
            chunk_text = "\n".join(current_lines).strip()
            if chunk_text:
                chunks.extend(self._maybe_split_large_section(
                    chunk_text, metadata, current_heading, len(chunks)
                ))

        # Renumber chunk indices
        for i, chunk in enumerate(chunks):
            chunk.chunk_index = i

        return chunks

    # ------------------------------------------------------------------
    # HTML Chunking
    # ------------------------------------------------------------------

    def _chunk_html(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """Split HTML by section/article/div boundaries."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            raise ImportError("beautifulsoup4 is required for HTML chunking.")

        soup = BeautifulSoup(text, "lxml")

        # Remove script/style
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        # Find section-level elements
        section_tags = soup.find_all(["section", "article", "div"])
        if not section_tags:
            # Fall back to body text
            body = soup.find("body") or soup
            return [Chunk(
                text=body.get_text(separator="\n", strip=True),
                metadata={**metadata, "strategy": self.strategy_name},
                chunk_index=0,
            )]

        chunks = []
        for i, section in enumerate(section_tags):
            text_content = section.get_text(separator="\n", strip=True)
            if not text_content or len(text_content) < 20:
                continue

            # Extract heading from h1-h6 if present
            heading = None
            heading_tag = section.find(["h1", "h2", "h3", "h4", "h5", "h6"])
            if heading_tag and self.extract_metadata:
                heading = heading_tag.get_text(strip=True)

            # Get tag class/id for metadata
            tag_meta = {}
            if self.extract_metadata:
                if section.get("id"):
                    tag_meta["html_id"] = section["id"]
                if section.get("class"):
                    tag_meta["html_class"] = " ".join(section["class"])

            chunks.append(Chunk(
                text=text_content,
                metadata={
                    **metadata,
                    **tag_meta,
                    "strategy": self.strategy_name,
                    "html_tag": section.name,
                    "section_heading": heading,
                },
                chunk_index=i,
            ))

        return chunks

    # ------------------------------------------------------------------
    # Code Chunking
    # ------------------------------------------------------------------

    def _chunk_code(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """
        Split source code by function and class definitions.
        Uses AST for Python, regex for other languages.
        """
        # Try Python AST
        if self._looks_like_python(text):
            return self._chunk_python_ast(text, metadata)

        # Generic regex-based splitting for other languages
        return self._chunk_code_regex(text, metadata)

    def _looks_like_python(self, text: str) -> bool:
        """Heuristic to detect Python code."""
        return bool(re.search(r"(def |class |import |from .+ import)", text))

    def _chunk_python_ast(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Use Python's AST to split by functions and classes."""
        import ast

        try:
            tree = ast.parse(text)
        except SyntaxError:
            return self._chunk_code_regex(text, metadata)

        lines = text.split("\n")
        total_lines = len(lines)

        # Collect top-level definitions
        definitions = []
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                definitions.append({
                    "type": "class" if isinstance(node, ast.ClassDef) else "function",
                    "name": node.name,
                    "start": node.lineno - 1,  # 0-based
                    "end": (node.end_lineno or total_lines) - 1,
                })

        if not definitions:
            # No functions/classes found — treat as single chunk
            return [Chunk(
                text=text,
                metadata={**metadata, "strategy": self.strategy_name},
                chunk_index=0,
            )]

        chunks = []
        # Include everything before the first definition
        if definitions[0]["start"] > 0:
            preamble = "\n".join(lines[:definitions[0]["start"]]).strip()
            if preamble:
                chunks.append(Chunk(
                    text=preamble,
                    metadata={**metadata, "strategy": self.strategy_name, "section": "preamble"},
                    chunk_index=0,
                ))

        # Chunk each definition
        for i, defn in enumerate(definitions):
            start = defn["start"]
            end = min(defn["end"] + 1, total_lines)
            code_block = "\n".join(lines[start:end])

            # If too large, try splitting by inner methods/functions
            if len(code_block) > self.max_section_size:
                sub_chunks = self._split_large_code_block(code_block, defn, metadata)
                chunks.extend(sub_chunks)
            else:
                chunks.append(Chunk(
                    text=code_block,
                    metadata={
                        **metadata,
                        "strategy": self.strategy_name,
                        "code_type": defn["type"],
                        "code_name": defn["name"],
                    },
                    chunk_index=len(chunks),
                ))

        # Renumber
        for i, c in enumerate(chunks):
            c.chunk_index = i

        return chunks

    def _split_large_code_block(
        self, code: str, defn: dict, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Split a large function/class into smaller logical blocks."""
        lines = code.split("\n")
        chunks = []
        buffer = [lines[0]]  # Start with the def/class line

        for line in lines[1:]:
            buffer.append(line)
            if len("\n".join(buffer)) > self.max_section_size:
                chunks.append(Chunk(
                    text="\n".join(buffer[:-1]),
                    metadata={
                        **metadata,
                        "strategy": self.strategy_name,
                        "code_type": defn["type"],
                        "code_name": defn["name"],
                        "sub_chunk": True,
                    },
                    chunk_index=len(chunks),
                ))
                buffer = [f"# ... {defn['name']} continued ...", buffer[-1]]

        if len(buffer) > 1:
            chunks.append(Chunk(
                text="\n".join(buffer),
                metadata={
                    **metadata,
                    "strategy": self.strategy_name,
                    "code_type": defn["type"],
                    "code_name": defn["name"],
                    "sub_chunk": True,
                },
                chunk_index=len(chunks),
            ))

        return chunks

    def _chunk_code_regex(
        self, text: str, metadata: Dict[str, Any]
    ) -> List[Chunk]:
        """Regex-based function/class detection for non-Python code."""
        # Match function and class definitions across common languages
        patterns = [
            # JavaScript/TypeScript: function, class, const/let/var arrow functions
            r"(?:^|\n)(export\s+)?(?:async\s+)?(?:function\s+\w+|class\s+\w+|(?:const|let|var)\s+\w+\s*=\s*(?:async\s*)?\()",
            # Java/C#/C++: method signatures
            r"(?:^|\n)(?:public|private|protected|static|virtual|override|abstract|final|synchronized)\s+\w+\s+\w+\s*\(",
            # Go: func
            r"(?:^|\n)func\s+\w+",
            # Rust: fn, impl, struct, trait
            r"(?:^|\n)(?:pub\s+)?(?:fn|impl|struct|trait|enum)\s+\w+",
        ]

        combined = "|".join(f"({p})" for p in patterns)
        matches = list(re.finditer(combined, text, re.MULTILINE))

        if len(matches) <= 1:
            return [Chunk(
                text=text,
                metadata={**metadata, "strategy": self.strategy_name},
                chunk_index=0,
            )]

        chunks = []
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            code_block = text[start:end].strip()

            if code_block:
                name_match = re.search(r"(?:function|class|func|fn|struct|impl)\s+(\w+)", code_block)
                code_name = name_match.group(1) if name_match else None

                chunks.append(Chunk(
                    text=code_block,
                    metadata={
                        **metadata,
                        "strategy": self.strategy_name,
                        "code_name": code_name,
                    },
                    chunk_index=len(chunks),
                ))

        return chunks

    # ------------------------------------------------------------------
    # Plain Text
    # ------------------------------------------------------------------

    def _chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Chunk]:
        """For plain text, split by double newlines (paragraphs)."""
        paragraphs = re.split(r"\n\s*\n", text)
        chunks = []

        buffer = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(buffer) + len(para) < self.max_section_size:
                buffer = buffer + "\n\n" + para if buffer else para
            else:
                if buffer:
                    chunks.append(Chunk(
                        text=buffer,
                        metadata={**metadata, "strategy": self.strategy_name},
                        chunk_index=len(chunks),
                    ))
                buffer = para

        if buffer:
            chunks.append(Chunk(
                text=buffer,
                metadata={**metadata, "strategy": self.strategy_name},
                chunk_index=len(chunks),
            ))

        return chunks

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _maybe_split_large_section(
        self,
        text: str,
        metadata: Dict[str, Any],
        heading: Optional[str],
        start_index: int,
    ) -> List[Chunk]:
        """If a section is too large, sub-split using recursive chunking."""
        if len(text) <= self.max_section_size:
            return [Chunk(
                text=text,
                metadata={
                    **metadata,
                    "strategy": self.strategy_name,
                    "section_heading": heading,
                },
                chunk_index=start_index,
            )]

        # Fall back to recursive splitting for large sections
        from src.chunkers.recursive_chunker import RecursiveChunker
        sub_chunker = RecursiveChunker(max_chunk_size=self.max_section_size)
        sub_chunks = sub_chunker.chunk(text, metadata)

        for chunk in sub_chunks:
            chunk.metadata["strategy"] = f"{self.strategy_name} + Recursive"
            chunk.metadata["section_heading"] = heading

        return sub_chunks
