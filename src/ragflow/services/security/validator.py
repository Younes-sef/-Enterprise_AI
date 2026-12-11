import hashlib
import os
from pathlib import Path
from typing import Set
from ragflow.config import settings


class SecurityError(Exception):
    """Raised when an operation violates path safety or access constraints."""
    pass


class PathValidator:
    """Security utility for canonical path validation and traversal prevention."""

    def __init__(
        self,
        allowed_base_dir: Path | str | None = None,
        allowed_extensions: Set[str] | None = None,
        max_file_size_mb: int | None = None,
    ):
        self.allowed_base_dir = (
            Path(allowed_base_dir).resolve() if allowed_base_dir else Path.cwd().resolve()
        )
        self.allowed_extensions = (
            allowed_extensions if allowed_extensions is not None else set(settings.allowed_extensions_list)
        )
        self.max_file_size_bytes = (
            (max_file_size_mb or settings.MAX_FILE_SIZE_MB) * 1024 * 1024
        )

    def validate_file_path(self, target_path: Path | str) -> Path:
        """Validate and canonicalize a target path against traversal and policy rules.
        
        Args:
            target_path: Path to the target file.
            
        Returns:
            Path: Canonicalized, verified absolute path.
            
        Raises:
            SecurityError: If traversal, bad extension, or size limit is violated.
            FileNotFoundError: If the target file does not exist.
        """
        path_obj = Path(target_path).resolve()

        # 1. Path Traversal Guard: Ensure target is within or under the allowed base directory
        try:
            path_obj.relative_to(self.allowed_base_dir)
        except ValueError:
            raise SecurityError(
                f"Path traversal detected: '{target_path}' resolves outside allowed boundary '{self.allowed_base_dir}'"
            )

        # 2. File Existence Guard
        if not path_obj.exists() or not path_obj.is_file():
            raise FileNotFoundError(f"File not found: '{path_obj}'")

        # 3. Extension Guard
        ext = path_obj.suffix.lower()
        if ext not in self.allowed_extensions:
            raise SecurityError(
                f"Unsupported file extension '{ext}'. Allowed extensions: {sorted(list(self.allowed_extensions))}"
            )

        # 4. File Size Guard
        file_size = path_obj.stat().st_size
        if file_size > self.max_file_size_bytes:
            raise SecurityError(
                f"File size {file_size / (1024 * 1024):.2f}MB exceeds limit of "
                f"{self.max_file_size_bytes / (1024 * 1024):.2f}MB"
            )

        return path_obj

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        """Compute SHA-256 checksum of a file efficiently with streaming chunks."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()

    @staticmethod
    def compute_doc_id(source: Path | str) -> str:
        """Derive a stable SHA-256 document ID from a normalized source path or URI.

        Source vs. content identity:
        - `doc_id` identifies the logical document location (stable across in-place edits).
        - `checksum` identifies the file's byte content (changes on modification).
        - Renaming or moving a file yields a new `doc_id`; previously indexed chunks
          at the old path remain untouched unless explicitly purged (no automatic
          cross-path migration).
        """
        raw = str(source).strip()
        if not raw:
            return hashlib.sha256(b"").hexdigest()
        if "://" in raw:
            normalized = raw
        else:
            normalized = os.path.normcase(str(Path(raw).resolve()))
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
