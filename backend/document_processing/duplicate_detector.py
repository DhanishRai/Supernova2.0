"""Content-hash based duplicate document detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from backend.models.document import DocumentRecord


@dataclass(frozen=True)
class DuplicateCheckResult:
    """Result of checking whether a file's SHA-256 hash already exists."""

    file_hash: str
    is_duplicate: bool
    existing_document: DocumentRecord | None = None


class DuplicateDetector:
    """Computes SHA-256 hashes to identify duplicate document uploads."""

    CHUNK_READ_BYTES = 65536

    def compute_bytes_hash(self, content: bytes) -> str:
        """Return the hexadecimal SHA-256 digest for an in-memory byte buffer."""
        return hashlib.sha256(content).hexdigest()

    def compute_file_hash(self, file_path: Path) -> str:
        """Return the hexadecimal SHA-256 digest for a file on disk."""
        if not file_path.exists():
            raise FileNotFoundError(f"Cannot hash missing file: {file_path}")

        digest = hashlib.sha256()
        with file_path.open("rb") as handle:
            while chunk := handle.read(self.CHUNK_READ_BYTES):
                digest.update(chunk)
        return digest.hexdigest()

    def check_duplicate(
        self,
        content: bytes,
        lookup_by_hash: Callable[[str], DocumentRecord | None],
    ) -> DuplicateCheckResult:
        """Hash content and query lookup_by_hash to detect existing duplicates."""
        file_hash = self.compute_bytes_hash(content)
        existing = lookup_by_hash(file_hash)
        return DuplicateCheckResult(
            file_hash=file_hash,
            is_duplicate=existing is not None,
            existing_document=existing,
        )
