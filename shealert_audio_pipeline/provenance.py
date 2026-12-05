"""Data identity / provenance helpers shared by every result-producing script.

Every result file should carry ``run_identity(...)``: split-file SHA-256, audit-CSV SHA-256,
cache directory, cache_config hash, seeds and library versions. Cache readers go through
``load_cached_npz`` which refuses an .npz whose embedded cache_config hash does not match the
expected one, or (for the frozen legacy caches that predate embedded hashes) whose SHA-256 does
not match the pinned registry ``output/cache_registry.json``.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

PIPELINE_ROOT = Path(__file__).resolve().parent
CACHE_REGISTRY = PIPELINE_ROOT / "output" / "cache_registry.json"


class CacheIdentityError(RuntimeError):
    """Raised when a cached embedding file does not match the expected configuration."""


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_config_hash(cache_config: Dict[str, Any]) -> str:
    """Portable 12-hex hash of a cache configuration (no absolute paths: callers pass file SHAs)."""
    payload = json.dumps(cache_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def library_versions() -> Dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "sklearn", "pandas", "tensorflow", "librosa", "soundfile"):
        try:
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        except Exception:  # library genuinely absent in this environment
            versions[name] = "not-installed"
    return versions


def run_identity(
    *,
    splits_file: Optional[Path] = None,
    audit_csv: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    cache_hash: Optional[str] = None,
    seeds: Iterable[int] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Identity block to embed in every result JSON/CSV sidecar."""
    identity: Dict[str, Any] = {
        "splits_file": str(splits_file) if splits_file else None,
        "splits_sha256": sha256_file(splits_file) if splits_file and Path(splits_file).exists() else None,
        "audit_csv": str(audit_csv) if audit_csv else None,
        "audit_sha256": sha256_file(audit_csv) if audit_csv and Path(audit_csv).exists() else None,
        "cache_dir": str(cache_dir) if cache_dir else None,
        "cache_config_hash": cache_hash,
        "seeds": [int(s) for s in seeds],
        "versions": library_versions(),
    }
    if extra:
        identity.update(extra)
    return identity


def _registry() -> Dict[str, Any]:
    if CACHE_REGISTRY.exists():
        return json.loads(CACHE_REGISTRY.read_text(encoding="utf-8"))
    return {}


def registry_key(npz_path: Path) -> str:
    """Registry key: path relative to the pipeline output folder, forward slashes."""
    path = Path(npz_path).resolve()
    try:
        return path.relative_to((PIPELINE_ROOT / "output").resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def load_cached_npz(npz_path: Path | str, expected_hash: Optional[str] = None, verify_registry: bool = True):
    """Open a cached-embedding .npz after checking its identity.

    * New caches embed ``cache_config_hash``: it must equal ``expected_hash`` when one is given.
    * Legacy caches without an embedded hash are checked against the pinned SHA-256 registry
      (``output/cache_registry.json``) when they are listed there.
    """
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    if "cache_config_hash" in data.files:
        embedded = str(data["cache_config_hash"])
        if expected_hash is not None and embedded != expected_hash:
            raise CacheIdentityError(
                f"{npz_path}: cache_config_hash {embedded} != expected {expected_hash}; re-extract or pass the right cache dir"
            )
        return data
    if verify_registry:
        entry = _registry().get(registry_key(npz_path))
        if entry is not None:
            actual = sha256_file(npz_path)
            if actual != entry["sha256"]:
                raise CacheIdentityError(f"{npz_path}: SHA-256 {actual[:12]} does not match pinned {entry['sha256'][:12]}")
        if expected_hash is not None and (entry is None or entry.get("cache_config_hash") != expected_hash):
            raise CacheIdentityError(f"{npz_path}: legacy cache has no recorded cache_config_hash {expected_hash}")
    return data
