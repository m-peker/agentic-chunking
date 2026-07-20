"""
Unified Document Loader

A factory-based loader that detects document format and applies the
appropriate preprocessing before passing text to the chunking pipeline.

Supported formats:
- .md, .markdown → Markdown
- .html, .htm → HTML
- .py, .js, .ts, .java, .go, .rs, etc. → Source Code
- .pdf → PDF (with OCR fallback)
- .docx → DOCX
- .txt → Plain Text
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, field


@dataclass
class LoadedDocument:
    """Represents a document that has been loaded and preprocessed."""
    filepath: str
    filename: str
    format: str  # "markdown", "html", "code", "pdf", "docx", "text"
    raw_text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    token_count: int = 0

    def __post_init__(self):
        if not self.token_count:
            from src.utils.helpers import count_tokens
            self.token_count = count_tokens(self.raw_text)


class DocumentLoader:
    """
    Unified document loader with format detection and preprocessing dispatch.

    Usage:
        loader = DocumentLoader()
        doc = loader.load("path/to/document.md")
        print(f"Loaded {doc.format} document: {doc.filename} ({doc.token_count} tokens)")
    """

    # Format detection map: extension → (format_name, preprocessor)
    FORMAT_MAP = {
        ".md": ("markdown", "preprocess_text"),
        ".markdown": ("markdown", "preprocess_text"),
        ".html": ("html", "preprocess_html"),
        ".htm": ("html", "preprocess_html"),
        ".py": ("code", "preprocess_code"),
        ".js": ("code", "preprocess_code"),
        ".ts": ("code", "preprocess_code"),
        ".tsx": ("code", "preprocess_code"),
        ".jsx": ("code", "preprocess_code"),
        ".java": ("code", "preprocess_code"),
        ".go": ("code", "preprocess_code"),
        ".rs": ("code", "preprocess_code"),
        ".cpp": ("code", "preprocess_code"),
        ".c": ("code", "preprocess_code"),
        ".rb": ("code", "preprocess_code"),
        ".php": ("code", "preprocess_code"),
        ".pdf": ("pdf", "preprocess_pdf"),
        ".docx": ("docx", "preprocess_docx"),
        ".txt": ("text", "preprocess_text"),
    }

    def load(self, filepath: str) -> LoadedDocument:
        """
        Load and preprocess a single document.

        Args:
            filepath: Path to the document.

        Returns:
            LoadedDocument with extracted text and metadata.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {filepath}")

        ext = path.suffix.lower()
        if ext not in self.FORMAT_MAP:
            raise ValueError(
                f"Unsupported format: {ext}. "
                f"Supported: {list(self.FORMAT_MAP.keys())}"
            )

        format_name, preprocessor_name = self.FORMAT_MAP[ext]

        # Dynamically call the appropriate preprocessor
        from src.document_loaders import preprocessors
        preprocess_fn = getattr(preprocessors, preprocessor_name)

        raw_text = preprocess_fn(filepath)

        doc = LoadedDocument(
            filepath=str(path.absolute()),
            filename=path.name,
            format=format_name,
            raw_text=raw_text,
            metadata={
                "extension": ext,
                "size_bytes": path.stat().st_size,
                "format": format_name,
            },
        )

        return doc

    def load_directory(self, directory: str, recursive: bool = True) -> list:
        """
        Load all supported documents from a directory.

        Args:
            directory: Path to the directory.
            recursive: If True, search subdirectories recursively.

        Returns:
            List of LoadedDocument objects.
        """
        dir_path = Path(directory)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        pattern = "**/*" if recursive else "*"
        all_files = dir_path.glob(pattern)

        documents = []
        errors = []

        for filepath in all_files:
            if not filepath.is_file():
                continue
            ext = filepath.suffix.lower()
            if ext not in self.FORMAT_MAP:
                continue

            try:
                doc = self.load(str(filepath))
                documents.append(doc)
            except Exception as e:
                errors.append((filepath.name, str(e)))

        if errors:
            print(f"\n⚠ Loaded {len(documents)} documents with {len(errors)} errors:")
            for fname, err in errors[:5]:
                print(f"  • {fname}: {err}")

        return documents
