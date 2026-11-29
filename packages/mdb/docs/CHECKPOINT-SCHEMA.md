# Checkpoint schema reference

A checkpoint (`run.dump`, `dbg.checkpoint`, `Run.checkpoint(durable=...)`; code in
`mdb.engine.checkpoint`) has three parts:

- the **state document** (schema `mdb-checkpoint-v2`): cuts, marks, edits, holds, the recipe and
  the list of tensor parts, as JSON;
- the **tensor parts**: content-addressed tensors, in the checkpoint file or as blobs of a
  project store;
- a sealed **`checkpoint-state` record** (envelope `mdb-record-v3`, see [RECORDS.md](RECORDS.md))
  whose body seals the document's sha256 and every part's sha256.

`mdb.core.checkpoint_schema.json_schema(name)` builds a JSON Schema (draft 2020-12) for
`mdb-checkpoint-v2` (the document) and `checkpoint-state` (the record body). As with the
symbol-table schemas (`frame.json_schema`), they are built in code, not shipped as files. The
module is standard library only, so a reader without torch can validate:

```python
import json
from mdb.core.checkpoint_schema import json_schema
print(json.dumps(json_schema("checkpoint-state"), indent=2))
```

`tests/test_checkpoint_schema.py` validates real checkpoints of tiny Qwen3 against both schemas.
It also checks that the required keys are exactly the keys the engine writes, so a new field
fails the test until the schema and this page list it. Both schemas are closed at the top level
and wherever the engine writes a literal with fixed keys. A mapping whose keys come from another
layer (model identity, execution contract, lineage, custody, procedure, edit manifests and
receipts, saturn_pub's execution point and surface) is an open object; the schema checks only
its type (and `lineage.root`, `procedure`'s three counts, `custody.schema`).

## Where the parts live

| Form | Document | Parts | Record |
|---|---|---|---|
| File (`run.dump(path)`, `save(run, path)`) | `document`: canonical JSON text | `tensors`: `{part_key: tensor}` | `record`: JSON text |
| Project (`dbg.checkpoint`, `save(run, project=...)`) | JSON blob of the project store (`body.document.ref`) | tensor blobs (`parts[i].ref`) | indexed under the session |
| Store (`s3://...`, `file:///...`, a directory) | as a project, copied by `checkpoint_store.copy` | same | `body.store.uri` names the store |

The file is a `torch.save` of `{schema: "mdb-checkpoint-file-v2", record, document, tensors}`.
These four keys are exactly `checkpoint_schema.FILE_KEYS`; any other key is refused. It is
loaded with `weights_only=True`.

## Part addressing

Every tensor is stored as **parts**: the block form the engine already holds. The first chunk is
the prefix cache, then rows after it come in power-of-two blocks (`aligned_blocks`), so a cut one
row later shares every part but the last few.

- A part's `sha256` is the sha256 of its contiguous CPU bytes (`ports.tensor_digest`). Its
  `dtype` is the torch dtype without the `torch.` prefix (`float32`, `bfloat16`, `int64`). Its
  `shape` is a list of ints.
- `part_key(sha256, dtype, shape)` = `<sha256>.<dtype>.<d0>x<d1>x...` (`scalar` for a 0-d part)
  is the key of the part in a file's `tensors`. Identical parts are stored once.
- In a project, `parts[i].ref` is the store's blob id. The pointer is resolved with the payload
  `sha256`, `shape` and `dtype`, so it is checked twice: by the store (the file) and by the
  resolver (the payload).
- `tensors[j]` is one held tensor: `{dtype, shape, stride, axis, parts}`. `parts` lists part
  indices, concatenated along `axis` (`null`: exactly one part).
- An encoded state value (`marks[*].cut.payload`) refers to tensors by index:
  `{"kind": "tensor", "t": j}`. Other values are `{"kind": "mapping", "items": {...}}`,
  `{"kind": "list" | "tuple", "items": [...]}` and `{"kind": "scalar", "value": ...}` (null,
  bool, int, float or text).

## The state document (`mdb-checkpoint-v2`)

Every key is always written (`checkpoint.build`).

| Field | Type | Meaning |
|---|---|---|
| `schema` | `"mdb-checkpoint-v2"` | |
| `name` | text or null | the name given to `save` |
| `model_identity` | text or mapping | `adapter.model_identity`; must equal the record's `model_identity` |
| `execution` | mapping | `adapter.execution`: dtype, device, kernels, numeric scope, library versions |
| `shape` | `{family, layers, kv_heads, head_dim, vocab}` | structural shape; any difference is refused at load |
| `prompt` | list of int | every prompt token |
| `prefill` | int | rows batched before the first stepped row |
| `lookahead` | `none`, `layer` or `auto` | the run's lookahead (the default for the reloaded run) |
| `history` | `cursor`, `row` or `root` | how far back marks are kept |
| `where` | text | the address of the cut (the cursor, or `at=`) |
| `cursor` | `{port, edits, cells}` | the port inside the pending layer and the edits staged there (null / empty unless the cut is the cursor) |
| `ancestry` | list of marks | marks before the first kept mark that carry committed edits, cells or a fed token (`cut` null) |
| `marks` | list of marks (at least 1) | the kept trail marks, root first and the cut last |
| `edit_tensors` | `{sha256: tensor index}` | the edit values and masks named by any edit |
| `captured` | `{address: tensor index}` | values stored for a replica's null check (default: the last prompt row's logits when the run computed them) |
| `holds` | list | active holds: `hold.describe()` (`name, address, port, layers, rows, source, kind, writes`) plus `cells`, `dropped` and, unless dropped, `snapshot` `{source, where, cut, tokens, values: {address: tensor index}}` |
| `recipe` | mapping | `Run.checkpoint()` at the cut (schema `mdb-engine-checkpoint-v1`): `name, model_identity, prompt_sha256, prefill, where, cut, transitions, port, lookahead, numeric_scope, edits, path_edits`, and `supplied` when tokens were fed. It is the input of `verify` |
| `lineage` | mapping | `root`: `prompt` or `checkpoint`; a rehydrated run adds `checkpoints` (the last 8 record ids); a replica adds `checkpoint`, `replica`, `cut`, `source_cut` |
| `parts` | list of `{sha256, shape, dtype, ref?}` | the parts (`ref` only in a project) |
| `tensors` | list of `{dtype, shape, stride, axis, parts}` | the held tensors |

A **mark** is `{fingerprint, transitions, row, label, phase, layer, supplied, cut, edits, cells,
fired, cell_fired}`. `edits`, `cells`, `fired`, `cell_fired` and `supplied` describe the
committed transition after the mark (empty, or null, for the cut's own mark). `cut` is null for
a mark whose state is not stored. Otherwise it is `{boundary, parent, execution_point, surface,
payload}`: the native `StateCut`. Stored cuts are the first kept mark, the cut, every row start
and every boundary of the cut's row in between.

## The record body (`checkpoint-state`)

Every key but `store` is always written (`checkpoint._body`). The structural integers are
declared plain in `core.kinds.CHECKPOINT_STATE`. `bytes` is the one labelled number.

| Field | Type | Meaning |
|---|---|---|
| `schema` | `"mdb-checkpoint-v2"` | the document schema |
| `name`, `where`, `history` | | as in the document |
| `port` | text or null | `cursor.port` |
| `cut`, `root` | `{fingerprint, transitions, row, label}` | the last and the first kept mark |
| `marks`, `stored_cuts` | int | kept marks; marks with a stored cut |
| `prompt` | `{tokens, length, sha256}` | the first 64 tokens, the length, `saturn_pub.values.digest` of all tokens |
| `procedure` | mapping | `kinds.procedure(run)`: `prefill, first_row, prompt_rows, default, text`, and `from_checkpoint` when the source run was rehydrated |
| `shape` | | as in the document |
| `source` | `{dtype, device}` | the source adapter's dtype (without `torch.`) and device |
| `lineage` | | as in the document |
| `recipe` | `{sha256, path_edits, staged}` | sha256 of the canonical recipe JSON, and counts of committed path edits and staged edits |
| `edited` | bool | whether the recipe has any path or staged edit |
| `holds` | list (at most 64) of `{name, address, dropped}` | |
| `captured` | list (at most 64) of addresses | sorted |
| `document` | `{state: "file", bytes, sha256}` or `{state: "stored", ref, bytes, sha256, tensor}` | sha256 of the canonical document text; `ref` and `tensor` (a tensor pointer) name the project blob |
| `tensors` | `{count, sha256, parts_sha256}` | `count` distinct part digests; `sha256` lists them sorted, 60 hex digests packed per string (because a record list holds at most 64 items), or null beyond 3,600 parts; `parts_sha256` = sha256 of the canonical JSON of the sorted list either way |
| `bytes` | `{value, authority: "measured"}` | bytes of the distinct parts written |
| `custody` | mapping | `custody.custody("mdb-stepped")` (always present) |
| `store` | `{uri}`, optional | the checkpoint store the blobs were published to (no credentials) |

## Hydrate path

`checkpoint.load(ref, project=None, store=None)` returns a `Checkpoint`. `Debugger.run_from(ref)`
and `Debugger.load_checkpoint(ref)` call it with the debugger's project. `ref` can be:

- a `Checkpoint` or a legacy `CoreFile`, returned as is;
- a file path, read by `load_file`. A legacy `mdb-core-file-v1` file goes to `core_file.load_v1`.
- a record id, or a unique prefix of at least 8 hex digits (`checkpoint_store.find_record`), in
  `project`. An id the project lacks is fetched from `store`, else `[storage] checkpoint_store`
  (`fetch`), into `project` or, with none attached, the local cache project.
- a `checkpoint-state` record mapping (its id), or a `Run.checkpoint(durable=...)` result (its
  `durable.path` or `durable.record`, and `durable.store`).

What loading checks:

- **File** (`load_file`): the schema and exactly the four file keys. The record is checked by
  `verify_record`: the seal, bounds and kind. Then `_verify_document`: the document text's sha256
  equals `body.document.sha256`; the document schema; the sorted part digests equal
  `body.tensors` (`sha256` when listed, `count` and `parts_sha256`); the prompt equals
  `body.prompt` (`sha256` and `length`); the first and last mark fingerprints equal `body.root`
  and `body.cut`; the recipe's sha256 equals `body.recipe.sha256`; the document's
  `model_identity` equals the record's. The file's `tensors` keys must equal the parts'
  `part_key`s, and every part's sha256, shape and dtype is checked before anything is used.
- **Project** (`load_record`): a blob the project lacks is copied from `store`, else
  `[storage] checkpoint_store`, else the store `body.store.uri` names (`MissingBlob` when none
  has it). The document goes through the same `_verify_document`. Each part is checked against
  its sha256 when it is first resolved.
- The body's other summary fields (`edited`, `holds`, `captured`, `lineage`, `bytes`, `source`,
  `procedure`) are not compared with the document at load. The document's sha256 binds the
  document. Those fields are a summary for readers.

`Checkpoint.run(adapter, *, lookahead=None, name=None, replica=False, check=True, verify=False,
root=None)` returns a `Run` at the checkpoint's cursor. Nothing before the cursor is recomputed.

- **Binding.** First the structural shape: another family, layer count, KV heads, head_dim or
  vocabulary is refused, `replica=True` included. Then the binding is exact when the model
  identity equals the document's and the canonical execution contract is equal too. Otherwise it
  is refused with "checkpoint of another model (model identity differs)" or "checkpoint of
  another execution (...)" (up to 6 differing flattened keys), unless `replica=True`.
- **Exact.** Each stored cut's `parent` must be the previous kept mark's fingerprint (otherwise
  "a broken chain"). Each stored cut is rebuilt from its parts by `StateCut.from_blocks`, which
  takes the adapter's model identity and execution, `boundary`, `parent`, the decoded payload,
  `execution_point` and `surface`. Its recomputed fingerprint must equal the mark's. So a changed
  tensor, another model or another execution never verifies. The run is rooted at the first kept
  cut (its fingerprint is checked again). The edit tensors are held (each re-hashed against its
  `edit_tensors` key), holds that were not dropped are re-armed from their snapshots, and the
  trail, ancestry, lineage (`checkpoints` += this id, last 8) and cursor are restored. The cursor
  must land on `where`.
- **Replica** (`replica=True` and not exact). The cut's state is decoded on CPU. Floating tensors
  are cast once to the adapter's dtype and device; other tensors are only moved. The state roots
  a new lineage `{root: "checkpoint", checkpoint, replica: True, cut, source_cut, checkpoints}`,
  and earlier marks with edits become ancestry.
- **Null check.** With `check=True` and captured values (exact or replica), `run.core_check` is
  `null_check`: a fresh twin is run to every captured address, and per address you get
  `max_abs_diff` (float64) and, for logits, `argmax_equal`. It is `ok` when every argmax agrees
  (and every difference is 0 for an exact binding). A replica with nothing captured gets
  `{state: "unresolved", ok: None}`; an exact run with nothing captured gets `None`.
- **Labels.** `run.core` describes the load (record, split, cut, exact or replica, dtypes, holds,
  `load_seconds`). `run.from_checkpoint` = `{checkpoint: <id>, path: "unverified"}` (plus
  `replica` and `null_check` for a replica). Every record sealed about the run carries it
  (`custody.from_checkpoint`, `procedure.from_checkpoint`) until the path is verified.
- **`verify`.** `Checkpoint.verify(adapter, root=None)` replays the recipe from the lineage root
  with the stored edit tensors: a fresh run of the prompt, or `root` (a `Run`, `Checkpoint` or
  path) for a lineage rooted at another checkpoint. It is `ok` when the replay reaches the cut's
  fingerprint. It raises `CheckpointUnverified` unless it is `ok`, including when it cannot check:
  another model or execution, or a foreign root without `root=`. `verify="report"` returns the
  result instead. `run(..., verify=True)` verifies first and raises.
  `run(..., verify="report")` stores the result as `run.core["verified"]`. Either way an `ok`
  result sets `run.from_checkpoint["path"] = "verified"`.

`load` refuses a string that names both an existing file and a checkpoint record of the project
("pass Path(...) for the file, or the record itself"). It also refuses a reference that is
neither a file nor a record id with a project or store ("no checkpoint at ..."), and a record
mapping with neither a project nor a store ("a checkpoint record needs the project that holds
it").
