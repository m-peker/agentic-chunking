"""
Document Preprocessors

Handles format-specific preprocessing:
- PDF: Text extraction, OCR fallback
- DOCX: XML-based text extraction
- HTML: Tag stripping, main content extraction
- Code: Comment removal, syntax tree parsing (optional)
"""

import re
from pathlib import Path
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# PDF Preprocessing
# ---------------------------------------------------------------------------

def preprocess_pdf(filepath: str) -> str:
    """
    Extract text from a PDF file. Uses PyMuPDF (fitz) for native text PDFs.
    Falls back to a warning for scanned/image-based PDFs that need OCR.

    Args:
        filepath: Path to the PDF file.

    Returns:
        Extracted text as a single string.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {filepath}")

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(filepath)
        text_parts = []
        for page in doc:
            page_text = page.get_text()
            if page_text.strip():
                text_parts.append(page_text)

        doc.close()

        text = "\n\n".join(text_parts).strip()

        # If no text was extracted, the PDF is likely scanned
        if not text:
            return _ocr_fallback(filepath)

        return _clean_extracted_text(text)

    except ImportError:
        raise ImportError(
            "PyMuPDF (fitz) is required for PDF processing. "
            "Install it with: pip install pymupdf"
        )


def _ocr_fallback(filepath: str) -> str:
    """Placeholder for OCR fallback. In production, integrate Tesseract or a cloud OCR API."""
    return (
        f"[WARNING] No extractable text found in {filepath}. "
        "This appears to be a scanned/image-based PDF. "
        "OCR processing is required but not configured. "
        "Consider using Tesseract OCR or a cloud-based OCR service."
    )


def _clean_extracted_text(text: str) -> str:
    """Clean up common PDF extraction artifacts."""
    # Remove excessive newlines
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    # Fix hyphenation at line breaks (word-\nword → wordword)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Remove form feed characters
    text = text.replace("\f", "\n")
    # Normalize whitespace
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# DOCX Preprocessing
# ---------------------------------------------------------------------------

def preprocess_docx(filepath: str) -> str:
    """
    Extract text from a .docx file using python-docx.

    Args:
        filepath: Path to the .docx file.

    Returns:
        Extracted text with paragraph structure preserved.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"DOCX not found: {filepath}")

    try:
        from docx import Document
        doc = Document(filepath)

        text_parts = []
        for para in doc.paragraphs:
            style = para.style.name if para.style else ""

            # Preserve heading structure
            if "Heading" in style or "heading" in style:
                level = 1
                match = re.search(r"(\d+)", style)
                if match:
                    level = int(match.group(1))
                prefix = "#" * min(level, 6)
                text_parts.append(f"\n{prefix} {para.text}\n")
            elif para.text.strip():
                text_parts.append(para.text)
            else:
                text_parts.append("")  # Preserve paragraph breaks

        # Also extract tables
        for table in doc.tables:
            table_lines = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                table_lines.append(" | ".join(cells))
            if table_lines:
                text_parts.append("\n" + "\n".join(table_lines) + "\n")

        return "\n\n".join(text_parts).strip()

    except ImportError:
        raise ImportError(
            "python-docx is required for DOCX processing. "
            "Install it with: pip install python-docx"
        )


# ---------------------------------------------------------------------------
# HTML Preprocessing
# ---------------------------------------------------------------------------

def preprocess_html(filepath: str) -> str:
    """
    Extract main text content from an HTML file, preserving semantic structure.

    Args:
        filepath: Path to the HTML file.

    Returns:
        Cleaned text with heading/section structure marked.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"HTML not found: {filepath}")

    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError(
            "beautifulsoup4 is required for HTML processing. "
            "Install it with: pip install beautifulsoup4 lxml"
        )

    html_content = path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(html_content, "lxml")

    # Remove script, style, nav, footer elements
    for tag in soup(["script", "style", "nav", "footer", "noscript", "iframe"]):
        tag.decompose()

    # Try to find main content
    main = soup.find("main") or soup.find("article") or soup.find("body") or soup

    # Convert to structured markdown-like text
    text_parts = []
    for element in main.descendants:
        if element.name is None:
            # Text node
            text = str(element).strip()
            if text:
                text_parts.append(text)
        elif element.name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(element.name[1])
            text_parts.append(f"\n{'#' * level} {element.get_text(strip=True)}\n")
        elif element.name == "p":
            text_parts.append(element.get_text(strip=True))
        elif element.name == "li":
            text_parts.append(f"• {element.get_text(strip=True)}")
        elif element.name in ("pre", "code"):
            text_parts.append(f"\n```\n{element.get_text()}\n```\n")
        elif element.name == "br":
            text_parts.append("\n")

    text = "\n".join(text_parts)
    # Clean up excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Code Preprocessing
# ---------------------------------------------------------------------------

def preprocess_code(filepath: str) -> str:
    """
    Prepare source code for chunking.
    Returns the raw code with a language tag for the document-based chunker.

    Args:
        filepath: Path to the code file.

    Returns:
        Code text with language marker.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Code file not found: {filepath}")

    ext_to_lang = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript",
        ".java": "java",
        ".go": "go",
        ".rs": "rust",
        ".cpp": "cpp",
        ".c": "c",
        ".rb": "ruby",
        ".php": "php",
    }
    language = ext_to_lang.get(path.suffix, "text")

    code = path.read_text(encoding="utf-8", errors="replace")

    # Try to use AST for Python to identify logical chunks
    if path.suffix == ".py":
        return _preprocess_python_ast(code)

    # For other languages, return raw code with language tag
    return f"<!-- language: {language} -->\n\n{code}"


def _preprocess_python_ast(code: str) -> str:
    """
    Use Python's AST to annotate function and class boundaries.
    This helps the document-based chunker split at logical code units.
    """
    try:
        import ast
        tree = ast.parse(code)

        annotations = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                annotations.append({
                    "type": "function",
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno,
                })
            elif isinstance(node, ast.ClassDef):
                annotations.append({
                    "type": "class",
                    "name": node.name,
                    "lineno": node.lineno,
                    "end_lineno": node.end_lineno,
                })

        # Sort by line number
        annotations.sort(key=lambda x: x["lineno"])

        # Insert annotation markers
        lines = code.split("\n")
        offset = 0
        for ann in annotations:
            marker = f"# ---- {ann['type']}: {ann['name']} ----"
            insert_pos = ann["lineno"] - 1 + offset
            if insert_pos < len(lines):
                lines.insert(insert_pos, marker)
                offset += 1

        return "\n".join(lines)

    except SyntaxError:
        # If AST parsing fails, return raw code
        return f"<!-- language: python -->\n\n{code}"


# ---------------------------------------------------------------------------
# Text / Markdown — pass-through
# ---------------------------------------------------------------------------

def preprocess_text(filepath: str) -> str:
    """Simple text file reader with encoding detection."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {filepath}")

    for enc in ["utf-8", "utf-16", "latin-1", "cp1252"]:
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return path.read_text(encoding="utf-8", errors="replace")
