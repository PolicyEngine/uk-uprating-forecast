"""Sealed records and their array files (REGISTRATION.md, Outputs)."""

import hashlib
import json
import os
from contextlib import contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def digest(record):
    """Hash canonical JSON as in the power checkpoints (REGISTRATION.md, Outputs)."""
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def seal(record):
    """Return a copy carrying its own checksum (REGISTRATION.md, Outputs)."""
    body = {key: value for key, value in record.items() if key != "sha256"}
    return {**body, "sha256": digest(body)}


def load(path):
    """Verify a checkpoint before returning it with its seal (REGISTRATION.md, On failure)."""
    return verified(Path(path).read_bytes(), path)


def verified(raw, path):
    """Verify the same bytes used for the manifest (REGISTRATION.md, Outputs)."""
    record = json.loads(raw)
    if not isinstance(record, dict) or record != seal(record):
        raise ValueError(f"checksum mismatch in {path}")
    return record


def sha256(path):
    """Hash the complete file, including any array header (REGISTRATION.md, Outputs)."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha256(chunks):
    """Hash consecutive draw blocks as C-order float64, without a file header (Forecast draws)."""
    digest = hashlib.sha256()
    for block in chunks:
        digest.update(np.ascontiguousarray(block, dtype="<f8"))
    return digest.hexdigest()


@contextmanager
def _atomic(path):
    """Publish a complete file in one rename (REGISTRATION.md, On failure)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            yield stream
            # A rename can reach the disk before the bytes do.
            stream.flush()
            os.fchmod(stream.fileno(), 0o644)
            os.fsync(stream.fileno())
        temp.replace(path)
    except BaseException:
        with suppress(OSError):
            temp.unlink(missing_ok=True)
        raise


def write_text(path, text):
    """Publish UTF-8 text for a record or manifest (REGISTRATION.md, Outputs)."""
    with _atomic(path) as stream:
        stream.write(text.encode("utf-8"))


def write(path, record):
    """Publish and return a sealed record (REGISTRATION.md, Outputs)."""
    sealed = seal(record)
    write_text(path, json.dumps(sealed, sort_keys=True, indent=1, allow_nan=False) + "\n")
    return sealed


def write_array(path, array):
    """Store contiguous little-endian float64 and return the file hash (REGISTRATION.md, Outputs)."""
    with _atomic(path) as stream:
        np.save(stream, np.ascontiguousarray(array, dtype="<f8"), allow_pickle=False)
    return sha256(path)
