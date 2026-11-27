"""Content-hash based duplicate document detection."""

from __future__ import annotations

import hashlib
from pathlib import Path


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
