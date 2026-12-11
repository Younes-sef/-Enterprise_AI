from pathlib import Path
from pypdf import PdfReader
from ragflow.interfaces.contracts import DocumentLoader
from ragflow.services.security.validator import PathValidator


class UnifiedDocumentLoader(DocumentLoader):
    """Production document loader supporting TXT, Markdown, and PDF with security guards."""

    def __init__(self, validator: PathValidator | None = None):
        self.validator = validator or PathValidator()

    def load(self, file_path: str | Path) -> tuple[str, dict]:
        """Validate, load, and extract textual content and file-level metadata.
        
        Args:
            file_path: Path to target file.
            
        Returns:
            tuple[str, dict]: Full extracted text and metadata dictionary.
        """
        verified_path = self.validator.validate_file_path(file_path)
        checksum = PathValidator.compute_sha256(verified_path)
        doc_id = PathValidator.compute_doc_id(verified_path)
        ext = verified_path.suffix.lower()

        metadata = {
            "doc_id": doc_id,
            "source": str(verified_path),
            "file_name": verified_path.name,
            "checksum": checksum,
            "extension": ext,
            "file_size": verified_path.stat().st_size,
        }

        if ext in (".txt", ".md"):
            with open(verified_path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
            return content, metadata

        elif ext == ".pdf":
            reader = PdfReader(str(verified_path))
            pages_text = []
            for i, page in enumerate(reader.pages):
                extracted = page.extract_text() or ""
                pages_text.append(extracted)
            content = "\n\n".join(pages_text)
            metadata["page_count"] = len(reader.pages)
            return content, metadata

        raise ValueError(f"Unhandled file extension '{ext}'")
