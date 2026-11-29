"""JSON Schemas (draft 2020-12) of a checkpoint (``mdb.engine.checkpoint``), built in code as
``analysis.symbols.frame.json_schema`` builds the symbol-table ones. Standard library only, so a
reader validates a checkpoint record or document without torch.

``json_schema(name)`` for ``name`` in ``SCHEMAS``:

* ``mdb-checkpoint-v2``: the state document (``checkpoint.build``), the JSON a checkpoint file
  holds as its ``document`` member or a project stores as a JSON blob.
* ``checkpoint-state``: the body of the sealed ``checkpoint-state`` record (``checkpoint._body``;
  its ``schema`` field is also ``mdb-checkpoint-v2``). The record envelope is ``mdb-record-v3``
  (``core.records``) and is not repeated here.

Both are closed at the top level and where the engine writes a literal of fixed keys; mappings
whose keys belong to another layer (model identity, execution contract, lineage, custody, the
procedure, edit manifests and receipts, saturn_pub's execution point and surface) are open
objects. ``docs/CHECKPOINT-SCHEMA.md`` describes every field and the hydrate path.

The self-contained file (``mdb-checkpoint-file-v2``) is a ``torch.save`` of
``{schema, record, document, tensors}`` (``FILE_KEYS``), not JSON: ``record`` and ``document``
are JSON text, ``tensors`` maps ``part_key`` (``<sha256>.<dtype>.<d0>x<d1>...``, ``scalar`` for
a 0-d part) to the part tensor.
"""
from __future__ import annotations

from typing import Any

DOCUMENT = "mdb-checkpoint-v2"          # the state document; also the record body's ``schema``
FILE = "mdb-checkpoint-file-v2"         # a self-contained checkpoint file (torch.save)
KIND = "checkpoint-state"               # the record kind (``core.kinds.CHECKPOINT_STATE``)
FILE_KEYS = ("schema", "record", "document", "tensors")
SCHEMAS = (DOCUMENT, KIND)

_HEX = "^[0-9a-f]{64}$"
_SHA = {"type": "string", "pattern": _HEX}
_INT = {"type": "integer", "minimum": 0}
_INTS = {"type": "array", "items": _INT}
_OBJ = {"type": "object"}
_OBJS = {"type": "array", "items": _OBJ}


def _closed(required: dict[str, Any], optional: dict[str, Any] | None = None,
            description: str | None = None) -> dict[str, Any]:
    out = {"type": "object", "required": list(required),
           "properties": {**required, **(optional or {})}, "additionalProperties": False}
    if description:
        out["description"] = description
    return out


def _null(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


# a value of a cut's state, encoded (``_Writer.encode``): tensors by descriptor index
_VALUE = {"oneOf": [
    _closed({"kind": {"const": "tensor"}, "t": _INT}),
    _closed({"kind": {"const": "mapping"},
             "items": {"type": "object", "additionalProperties": {"$ref": "#/$defs/value"}}}),
    _closed({"kind": {"enum": ["list", "tuple"]},
             "items": {"type": "array", "items": {"$ref": "#/$defs/value"}}}),
    _closed({"kind": {"const": "scalar"},
             "value": {"type": ["null", "boolean", "integer", "number", "string"]}}),
]}

_CUT = _closed({
    "boundary": {"type": "string"},
    "parent": _null(_SHA),
    "execution_point": _null(_OBJ),
    "surface": _null(_OBJ),
    "payload": {"$ref": "#/$defs/value"},
}, description="a kept native StateCut: fingerprint inputs and the encoded state")

_MARK = _closed({
    "fingerprint": _SHA, "transitions": _INT, "row": _INT, "label": {"type": "string"},
    "phase": {"type": "string"}, "layer": {"type": "integer"},
    "supplied": _null({"type": "integer"}),
    "cut": _null({"$ref": "#/$defs/cut"}),
    "edits": _OBJS, "cells": _OBJS, "fired": _OBJS, "cell_fired": _OBJS,
}, description="a trail mark; edits/cells/fired/cell_fired are the committed transition after "
               "it (empty for the cursor's own mark)")

_PART = _closed({"sha256": _SHA, "shape": _INTS, "dtype": {"type": "string"}},
                {"ref": _SHA},
                description="one content-addressed tensor part; ref: the project store blob")

_TENSOR = _closed({
    "dtype": {"type": "string"}, "shape": _INTS, "stride": _INTS,
    "axis": _null(_INT), "parts": _INTS,
}, description="a held tensor as parts concatenated along axis (None: one part)")

_HOLD = {"type": "object",
         "required": ["name", "address", "port", "layers", "rows", "source", "kind", "writes",
                      "cells", "dropped"],
         "properties": {
             "name": {"type": "string"}, "address": {"type": "string"},
             "port": {"type": "string"}, "layers": _INTS, "rows": _null(_INTS),
             "source": {"type": "string"}, "kind": {"enum": ["value", "norm-scale"]},
             "writes": {"type": "array", "items": {"type": "string"}}, "cells": _OBJS,
             "dropped": {"type": "boolean"},
             "snapshot": _closed({
                 "source": {"type": "string"}, "where": {"type": "string"}, "cut": _SHA,
                 "tokens": _INTS,
                 "values": {"type": "object", "additionalProperties": _INT}})},
         "additionalProperties": False}

_TEXT = {"type": "string"}
_RECIPE = _closed({
    "schema": {"const": "mdb-engine-checkpoint-v1"}, "name": _null(_TEXT),
    "model_identity": {}, "prompt_sha256": _SHA, "prefill": _INT, "where": _TEXT, "cut": _SHA,
    "transitions": _INT, "port": _null(_TEXT), "lookahead": {"enum": ["none", "layer", "auto"]},
    "numeric_scope": _OBJ, "edits": _OBJS, "path_edits": _OBJS,
}, {"supplied": {"type": "array"}}, description="Run.checkpoint() at the cut: restore input")

_LINEAGE = {"type": "object", "required": ["root"],
            "properties": {"root": {"enum": ["prompt", "checkpoint"]},
                           "checkpoints": {"type": "array", "items": _SHA}}}

_DOCUMENT_PROPERTIES: dict[str, Any] = {
    "schema": {"const": DOCUMENT},
    "name": _null({"type": "string"}),
    "model_identity": {"description": "adapter.model_identity (text or mapping)"},
    "execution": {**_OBJ, "description": "adapter.execution: the execution contract"},
    "shape": {"$ref": "#/$defs/shape"},
    "prompt": _INTS,
    "prefill": _INT,
    "lookahead": {"enum": ["none", "layer", "auto"]},
    "history": {"enum": ["cursor", "row", "root"]},
    "where": {"type": "string"},
    "cursor": _closed({"port": _null({"type": "string"}), "edits": _OBJS, "cells": _OBJS}),
    "ancestry": {"type": "array", "items": {"$ref": "#/$defs/mark"}},
    "marks": {"type": "array", "items": {"$ref": "#/$defs/mark"}, "minItems": 1},
    "edit_tensors": {"type": "object", "propertyNames": {"pattern": _HEX},
                     "additionalProperties": _INT},
    "captured": {"type": "object", "additionalProperties": _INT},
    "holds": {"type": "array", "items": _HOLD},
    "recipe": _RECIPE,
    "lineage": _LINEAGE,
    "parts": {"type": "array", "items": {"$ref": "#/$defs/part"}},
    "tensors": {"type": "array", "items": {"$ref": "#/$defs/tensor"}},
}

_SHAPE = _closed({"family": {"type": "string"}, "layers": _INT, "kv_heads": _INT,
                  "head_dim": _INT, "vocab": _INT})
_PLACE = _closed({"fingerprint": _SHA, "transitions": _INT, "row": _INT,
                  "label": {"type": "string"}})
_DOCUMENT_POINTER = {"oneOf": [
    _closed({"state": {"const": "file"}, "bytes": _INT, "sha256": _SHA}),
    _closed({"state": {"const": "stored"}, "ref": _SHA, "bytes": _INT, "sha256": _SHA,
             "tensor": _closed({"kind": {"const": "tensor"}, "ref": _SHA, "sha256": _SHA,
                                "shape": _INTS, "dtype": {"type": "string"}})}),
]}

_BODY_PROPERTIES: dict[str, Any] = {
    "schema": {"const": DOCUMENT},
    "name": _null({"type": "string"}),
    "where": {"type": "string"},
    "port": _null({"type": "string"}),
    "cut": _PLACE,
    "root": _PLACE,
    "history": {"enum": ["cursor", "row", "root"]},
    "marks": _INT,
    "stored_cuts": _INT,
    "prompt": _closed({"tokens": {**_INTS, "maxItems": 64}, "length": _INT, "sha256": _SHA}),
    "procedure": {"type": "object", "required": ["prefill", "first_row", "prompt_rows"]},
    "shape": _SHAPE,
    "source": _closed({"dtype": {"type": "string"}, "device": {"type": "string"}}),
    "lineage": _LINEAGE,
    "recipe": _closed({"sha256": _SHA, "path_edits": _INT, "staged": _INT}),
    "edited": {"type": "boolean"},
    "holds": {"type": "array", "maxItems": 64, "items": _closed({
        "name": {"type": "string"}, "address": {"type": "string"},
        "dropped": {"type": "boolean"}})},
    "captured": {"type": "array", "maxItems": 64, "items": {"type": "string"}},
    "document": _DOCUMENT_POINTER,
    "tensors": _closed({
        "count": _INT,
        "sha256": _null({"type": "array", "maxItems": 60,
                         "items": {"type": "string", "pattern": "^([0-9a-f]{64}){1,60}$"}}),
        "parts_sha256": _SHA}),
    "bytes": _closed({"value": {"type": "number", "minimum": 0},
                      "authority": {"const": "measured"}}),
    "custody": {"type": "object", "required": ["schema"]},
}
_BODY_OPTIONAL = {"store": _closed({"uri": {"type": "string"}})}


def json_schema(name: str = DOCUMENT) -> dict[str, Any]:
    """The JSON Schema (draft 2020-12) of ``name``: ``mdb-checkpoint-v2`` (the state document)
    or ``checkpoint-state`` (the sealed record's body)."""
    if name not in SCHEMAS:
        raise ValueError(f"schema is one of {SCHEMAS}")
    base: dict[str, Any] = {"$schema": "https://json-schema.org/draft/2020-12/schema",
                            "$id": f"https://mdb.local/schemas/{name}.json", "title": name}
    if name == DOCUMENT:
        return {**base, **_closed(_DOCUMENT_PROPERTIES), "$defs": {
            "value": _VALUE, "cut": _CUT, "mark": _MARK, "part": _PART, "tensor": _TENSOR,
            "shape": _SHAPE}}
    return {**base, **_closed(_BODY_PROPERTIES, _BODY_OPTIONAL),
            "x-record-kind": {"kind": KIND, "schema": "mdb-record-v3"}}


__all__ = ["DOCUMENT", "FILE", "FILE_KEYS", "KIND", "SCHEMAS", "json_schema"]
