"""SHA256 checksum computation and verification."""

import hashlib
from pathlib import Path
from typing import Optional
from src.logging_setup import get_logger

logger = get_logger(__name__)


def compute_checksum(file_path: str, chunk_size: int = 65536) -> str:
    """Compute SHA256 hash of a file."""
    sha256 = hashlib.sha256()
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            sha256.update(chunk)

    checksum = sha256.hexdigest()
    logger.debug(f"Computed checksum for {path.name}: {checksum}")
    return checksum


def verify_checksum(file_path: str, expected_hash: str) -> bool:
    """Verify that file matches expected checksum."""
    actual_hash = compute_checksum(file_path)
    matches = actual_hash == expected_hash

    if matches:
        logger.debug(f"Checksum verified for {Path(file_path).name}")
    else:
        logger.warning(
            f"Checksum MISMATCH for {Path(file_path).name}: "
            f"expected {expected_hash}, got {actual_hash}"
        )

    return matches


def checksum_from_file(checksum_file_path: str) -> Optional[str]:
    """Read checksum from a file (e.g., from SHA256 file)."""
    path = Path(checksum_file_path)
    if not path.exists():
        return None

    with open(path, "r") as f:
        line = f.read().strip()
        # Handle format: "abc123...  filename.csv"
        hash_value = line.split()[0] if line else None
        return hash_value
