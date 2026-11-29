"""Bundles: a named checkpoint and the records that reference it, as one directory another project
imports (``export NAME to=DIR``; ``start from=DIR`` or ``Debugger.import_bundle(DIR)``).

Layout (a ``core.checkpoint_store.DirectoryStore`` plus a manifest and the recipe)::

    <dir>/bundle.json                    schema, name, the checkpoint-state record id, the
                                         checkpoint record and recipe ids (or null), record ids
    <dir>/tensors/<sha256>.safetensors   blobs: the state's document and parts, the recipe's
                                         edit tensors and token ids, the records' tensor pointers
    <dir>/records/<record id>.json       sealed records
    <dir>/recipes/<fingerprint>.json     the replay recipe of the named checkpoint

The records that reference the checkpoint are every record of the project whose sealed JSON names
the checkpoint-state record id (a record about a run started from it carries the id in
``custody.from_checkpoint``). Blobs are checked against their sha256 and records against their
seals both ways (``checkpoint_store``); importing twice is a no-op.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SCHEMA = "mdb-bundle-v1"
MANIFEST = "bundle.json"


def is_bundle(path: Any) -> bool:
    return isinstance(path, (str, Path)) and (Path(path).expanduser() / MANIFEST).is_file()


def _send(source: Any, target: Any, shas: list[str]) -> None:
    for sha in dict.fromkeys(shas):
        if not target.has(sha):
            target.put(sha, source.get(sha))


def _recipe_blobs(recipe: dict[str, Any]) -> list[str]:
    from mdb.core import recipe as recipes

    refs = [p["ref"] for p in recipes.tensor_pointers(recipe)]
    if isinstance(recipe["tokens"], dict):
        refs.append(recipe["tokens"]["ref"])
    return refs


def _tensor_refs(record: dict[str, Any]) -> list[str]:
    return [p["ref"] for p in record.get("pointers", ()) if p.get("kind") == "tensor"]


def write(project: Any, name: str, path: Any, *, session_id: str | None = None) -> dict[str, Any]:
    """Write checkpoint ``name`` of ``project`` (``session_id``'s first, as ``restart``) and the
    records that reference it to the directory ``path``; returns the manifest."""
    from mdb.core import checkpoint_store as stores
    from mdb.core import index
    from mdb.core import recipe as recipes

    from .checkpoint import find_named

    state = find_named(project, name, session_id=session_id)
    if state is None:
        raise ValueError(f"no checkpoint named {name!r} in project {project.root} (checkpoint "
                         "NAME stores one)")
    out = Path(path).expanduser().absolute()
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty: export writes a new bundle directory")
    local, target = stores.ProjectStore(project), stores.DirectoryStore(out)
    stores.copy(state, None, local, target)
    checkpoint = recipes.find_checkpoint(project, name, session_id=state["session_id"])
    recipe = None
    if checkpoint is not None and checkpoint["body"]["cut"] == state["body"]["cut"]["fingerprint"]:
        recipe = recipes.load(project, checkpoint["body"]["recipe"])
        _send(local, target, _recipe_blobs(recipe))
        target._put(f"recipes/{recipe['fingerprint']}.json",
                    json.dumps(recipe, sort_keys=True).encode())
        target.put_record(checkpoint)
    else:
        checkpoint = None
    referencing = []
    for session in project.sessions():
        for record in index.list_records(project, session["session_id"]):
            if record.get("verified") is False or "pointers" not in record \
                    or record["id"] == state["id"] or state["id"] not in json.dumps(record):
                continue
            _send(local, target, _tensor_refs(record))
            target.put_record(record)
            referencing.append(record["id"])
    manifest = {"schema": SCHEMA, "name": name, "state": state["id"],
                "checkpoint": None if checkpoint is None else checkpoint["id"],
                "recipe": None if recipe is None else recipe["fingerprint"],
                "records": referencing}
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def read(project: Any, path: Any) -> dict[str, Any]:
    """Import the bundle at ``path`` into ``project``: blobs, the recipe, every record (each
    opens its session under the record's model identity and execution). Returns the
    checkpoint-state record as the project indexes it."""
    from mdb.core import checkpoint_store as stores
    from mdb.core import kinds  # noqa: F401 (declares the record kinds a bundle may hold)
    from mdb.core import recipe as recipes

    from .checkpoint import find_record

    root = Path(path).expanduser().absolute()
    manifest = json.loads((root / MANIFEST).read_text())
    if manifest.get("schema") != SCHEMA:
        raise ValueError(f"{root} is not an {SCHEMA} bundle (schema {manifest.get('schema')!r})")
    source, local = stores.DirectoryStore(root), stores.ProjectStore(project)

    def record(identifier: str) -> dict[str, Any]:
        found = source.find_record(identifier)
        if found is None or found["id"] != identifier:
            raise ValueError(f"bundle {root} lacks record {identifier}")
        return found

    state = record(manifest["state"])
    stores.copy(state, None, source, local)
    if manifest["recipe"] is not None:
        data = source._get(f"recipes/{manifest['recipe']}.json")
        if data is None:
            raise ValueError(f"bundle {root} lacks recipe {manifest['recipe']}")
        recipe = json.loads(data)
        checkpoint = record(manifest["checkpoint"])
        _send(source, local, _recipe_blobs(recipe))
        local.put_record(checkpoint)
        recipes.save(project, checkpoint["session_id"], recipe)
    for identifier in manifest["records"]:
        found = record(identifier)
        _send(source, local, _tensor_refs(found))
        local.put_record(found)
    return find_record(project, state["id"])


__all__ = ["MANIFEST", "SCHEMA", "is_bundle", "read", "write"]
