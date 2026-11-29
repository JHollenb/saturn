"""Offline Neuronpedia identities, without importing SAELens code or model frameworks.

Explicit mappings override basis metadata, then the installed SAELens registry.
All identities are supplied information, never a measured correspondence.
"""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any

_PART = re.compile(r"[A-Za-z0-9_.-]+\Z")


def _identity(value: Any) -> tuple[str, str] | None:
    if isinstance(value, str):
        parts = value.split("/")
    elif isinstance(value, dict):
        parts = [value.get("model"), value.get("source")]
    else:
        return None
    if len(parts) != 2 or not all(isinstance(p, str) and _PART.fullmatch(p)
                                  and p not in (".", "..") for p in parts):
        return None
    return parts[0], parts[1]


def _registry_path() -> Path | None:
    try:
        dist = distribution("sae-lens")
    except PackageNotFoundError:
        return None
    path = Path(dist.locate_file("sae_lens/pretrained_saes.yaml"))
    return path if path.is_file() else None


@lru_cache(maxsize=4)
def _registry(path: str, mtime: int, size: int) -> tuple[dict, str]:
    # File identity invalidates the cache after an installed registry is updated.
    import yaml

    raw = Path(path).read_bytes()
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as error:
        raise ValueError("invalid SAELens registry") from error
    if not isinstance(data, dict):
        raise ValueError("SAELens registry is not a mapping")
    return data, hashlib.sha256(raw).hexdigest()


def feature_url(mapping: dict[str, Any] | None, release: str | None, sae_id: str | None,
                feature: int, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve a feature from explicit ids, ``metadata.neuronpedia_id`` or SAELens.

    Automatic links record their source (and registry digest). Existing explicit-map
    results keep their serialized form. Missing/invalid metadata is a diagnostic,
    never an obstacle to collecting numerical evidence. Nothing is downloaded.
    """
    key = f"{release}/{sae_id}"
    origin = None
    if mapping is not None and key in mapping:
        value = mapping[key]
    elif metadata is not None and metadata.get("neuronpedia_id") is not None:
        value = metadata["neuronpedia_id"]
        origin = {"kind": "sae-metadata"}
    else:
        value = None
        repo = (metadata or {}).get("repo")
        filename = (metadata or {}).get("file")
        if (release and sae_id) or (repo and filename):
            try:
                path = _registry_path()
                if path is not None:
                    stat = path.stat()
                    data, digest = _registry(str(path), stat.st_mtime_ns, stat.st_size)
                    matches = []
                    suites = [(release, data.get(release, {}))] if release and sae_id else data.items()
                    for name, suite in suites:
                        if not isinstance(suite, dict):
                            continue
                        if not (release and sae_id) and suite.get("repo_id") != repo:
                            continue
                        entries = suite.get("saes", [])
                        if not isinstance(entries, list):
                            raise ValueError("SAELens saes must be a list")
                        for entry in entries:
                            if not isinstance(entry, dict):
                                continue
                            if (entry.get("id") == sae_id if release and sae_id
                                    else entry.get("path") == filename):
                                matches.append((name, entry))
                    if len(matches) == 1:
                        resolved_release, entry = matches[0]
                        value = entry.get("neuronpedia")
                        origin = {"kind": "saelens-registry", "sha256": digest,
                                  "release": resolved_release, "sae_id": entry.get("id")}
            except (ImportError, OSError, ValueError):
                return {"state": "unresolved", "reason": "cannot read the local SAELens registry; "
                        "supply a Neuronpedia mapping or SAE metadata"}
        if value is None:
            return {"state": "unresolved", "reason": f"no Neuronpedia id for {key} in "
                    "explicit mappings, SAE metadata or the local SAELens registry; "
                    "supply model/source ids (SAELens ids are not Neuronpedia ids)"}
    identity = _identity(value)
    if identity is None or not isinstance(feature, int) or isinstance(feature, bool) or feature < 0:
        return {"state": "unresolved", "reason": "invalid Neuronpedia identity or feature index"}
    model, source = identity
    out: dict[str, Any] = {
        "url": f"https://www.neuronpedia.org/{model}/{source}/{feature}", "verified": "supplied"}
    if origin is not None:
        out["origin"] = origin
    return out
