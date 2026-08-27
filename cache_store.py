"""Versioned, atomic local pickle cache for expensive derived artifacts."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

CACHE_SCHEMA = 1
CACHE_DIR = Path(".cache/latent_steering")

def cache_key(namespace: str, inputs: dict[str, Any]) -> str:
    canonical = json.dumps({"schema": CACHE_SCHEMA, "namespace": namespace, "inputs": inputs},
                           sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()

def cache_path(namespace: str, key: str) -> Path:
    safe_namespace = "".join(c for c in namespace if c.isalnum() or c in "-_")
    return CACHE_DIR / safe_namespace / f"{key}.pkl"

def load_pickle(namespace: str, key: str) -> Any | None:
    """Load only app-created cache entries. Corrupt/incompatible entries are misses."""
    path = cache_path(namespace, key)
    try:
        if path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as handle:
            envelope = pickle.load(handle)
        if envelope.get("schema") != CACHE_SCHEMA or envelope.get("key") != key:
            return None
        return envelope["value"]
    except (OSError, EOFError, pickle.PickleError, AttributeError, KeyError, TypeError):
        return None

def save_pickle(namespace: str, key: str, value: Any) -> Path:
    """Atomically persist an app-created cache entry with private permissions."""
    target = cache_path(namespace, key)
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(target.parent, 0o700)
    envelope = {"schema": CACHE_SCHEMA, "key": key, "value": value}
    fd, temporary = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=target.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(envelope, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        os.chmod(target, 0o600)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target
