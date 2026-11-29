"""Record kinds of the analysis layer, declared where every reader finds them.

``mdb.core.records`` loads this module, so a process that only reads a project (no torch, no
``mdb.analysis``) can verify ``forecast``, ``whatif``, ``circuit`` and ``symbol-table``
records. The analysis modules use these same constants; re-declaring an identical spec is a
no-op and a different one fails, so the two can never drift apart silently.
"""

from __future__ import annotations

from .records import declare_kind

# The prefill split a record's numbers were computed under: ``prefill`` prompt rows
# batched, ``first_row`` the run's first stepped row (its root), ``prompt_rows`` the prompt
# length. Optional in every kind below (records written before the split was recorded lack it;
# their cut fingerprint alone binds the split); ``sweep`` requires it.
PROCEDURE = ("procedure.prefill", "procedure.first_row", "procedure.prompt_rows")


def procedure(run) -> dict:
    """The ``procedure`` field of a record about ``run``: its prefill split as plain data."""
    prefill = int(run.prefill)
    rows = len(run.tokens)
    first = int(getattr(run, "first_row", prefill))
    batched = "no row batched" if prefill == 0 else f"rows 0..{prefill - 1} batched"
    out = {"prefill": prefill, "first_row": first, "prompt_rows": rows,
           "default": prefill == rows - 1,
           "text": f"prefill={prefill}: {batched}, first stepped row t{first}"}
    origin = getattr(run, "from_checkpoint", None)
    if origin is not None:
        # the run is rooted at a checkpoint whose path is trusted, not recomputed, until
        # verified (``Run.from_checkpoint``)
        out["from_checkpoint"] = dict(origin)
    return out


FORECAST = declare_kind(
    "forecast",
    required=("schema", "target", "sealed_at", "method", "operands", "predicted", "bound"),
    plain_numeric=("sealed_at.row", "sealed_at.index", "sealed_at.transition",
                   "sealed_at.receipts.count", "target.row", "target.index", "target.indices",
                   "operands.*.shape", "predicted.shape", "predicted.token",
                   "edits_at_seal.*.row", "edits_at_seal.*.layer",
                   "method.summary.count", "method.summary.global_steps.count",
                   "method.summary.proof_counts.*.count", "method.summary.layer_counts.*.layer",
                   "method.summary.layer_counts.*.count", "method.summary.chain_pointer.bytes",
                   "operands_summary.count", "operands_summary.listed",
                   "operands_summary.rest.count", "operands_summary.pointer.bytes",
                   "emulated.shape", "emulated.token", "emulated.rounding_origin.head",
                   "staged.count", "staged.included.*.*.row", "staged.included.*.*.layer",
                   "staged.included.*.*.value.shape", "staged.included.cells.*.rows",
                   "staged.included.cells.*.kv", "staged.included.cells.*.d",
                   *PROCEDURE),
)

WHATIF = declare_kind(
    "whatif",
    required=("schema", "edit", "consumer", "sealed_at", "mode", "prediction"),
    plain_numeric=("edit.row", "edit.layer", "edit.mask_count", "edit.shape", "consumer.row",
                   "consumer.index", "consumer.indices", "sealed_at.row", "sealed_at.index",
                   "sealed_at.transition", "operands.*.shape", "edit.cell.**",
                   "edit.origin.shape", "operands_summary.count", "operands_summary.listed",
                   "operands_summary.rest.count", "operands_summary.pointer.bytes", *PROCEDURE),
)

CIRCUIT = declare_kind(
    "circuit",
    required=("schema", "consumer", "where", "root", "closure"),
    plain_numeric=("k", "depth", "count", "edits.count", *PROCEDURE),
)

# ``circuit test ID ref=NAME``: a circuit patched natively from a reference run (or a prompt
# set's mean). Every number is labelled; the component list is a sha256-checked blob.
CIRCUIT_TEST = declare_kind(
    "circuit-test",
    required=("schema", "circuit", "consumer", "where", "reference", "components", "margins",
              "resolution", "ratios"),
    plain_numeric=PROCEDURE,
)

SYMBOL_TABLE = declare_kind(
    "symbol-table",
    required=("schema", "where", "consumer", "bindings", "unbound", "page"),
    plain_numeric=("page.offset", "page.limit", "page.total", "rows", "bindings.*.rows",
                   "bindings.*.token", "bindings.*.omitted", "bindings.*.count",
                   "accounting.heads", *PROCEDURE, "bindings.*.content.*.best",
                   "bindings.*.content.*.size", "bindings.*.content.*.truth_rank",
                   "bindings.*.content.vocab_top.tokens", "bindings.*.hop.edge.mlp.*.layer",
                   "bindings.*.hop.edge.mlp.*.omitted.count", "bindings.*.hop.edge.reread.*.layer",
                   "bindings.*.hop.edge.mlp.*.spectral.bins",
                   "bindings.*.hop.edge.mlp.*.spectral.top_bins",
                   "bindings.*.hop.edge.mlp.*.spectral.neurons_at_same_fraction",
                   # candidate flags, nulls, co-readouts, switched
                   # readouts, foreign names, feature components, candidate-set provenance
                   "bindings.*.content.*.truth", "bindings.*.content.*.lexical_null.best",
                   "bindings.*.content.*.lexical_null.truth_rank",
                   "bindings.*.content.*.lexical_null.source_token",
                   "bindings.*.content.*.co.*.rank", "bindings.*.content.*.co.*.*.best",
                   "bindings.*.content.*.co.*.*.truth_rank",
                   "bindings.*.content.*.switched.best", "bindings.*.content.*.switched.truth",
                   "bindings.*.content.*.switched.decoded",
                   "bindings.*.content.*.switched.truth_rank",
                   "bindings.*.labels.**", "bindings.*.position", "bindings.*.full.bytes",
                   "bindings.*.full.tensor.shape.*",
                   "bindings.*.pieces_of_word.index", "bindings.*.pieces_of_word.count", "bindings.*.foreign.**", "bindings.*.readers.*.foreign.**",
                   "bindings.*.finite.full.bytes", "bindings.*.finite.full.tensor.shape.*",
                   "bindings.*.causal.doses.policy.n", "bindings.*.causal.doses.policy.budget",
                   "bindings.*.causal.doses.policy.tokens", "bindings.*.causal.doses.runs",
                   "bindings.*.causal.doses.points.*.winner",
                   "bindings.*.causal.doses.points.*.predicted",
                   "bindings.*.causal.doses.winners",
                   "bindings.*.causal.doses.envelope.segments.*.winner",
                   "bindings.*.causal.doses.envelope.omitted",
                   "interactions.order", "interactions.runs",
                   "ledger.rows", "ledger.count",
                   "labels.**", "candidate_sets.*.size", "candidate_sets.*.truth",
                   "candidate_sets.*.words_collide_within", "candidate_sets.*.multi_piece_words",
                   "candidate_sets.*.first_tokens_shared_across",
                   "components.*.reader_row", "components.*.components.*.feature",
                   "components.*.components.*.saelens.feature",
                   "components.*.components.*.ct_node.**", "components.*.basis.k",
                   "components.*.components.*.content.*.best",
                   "components.*.components.*.content.*.size",
                   "components.*.components.*.content.*.truth_rank",
                   "components.*.components.*.content.vocab_top.tokens",
                   # machine backends (mdb.machines): a binding over site-bit x
                   # tick-interval cells (docs/SYMBOL-TABLE-SCHEMA.md "Machine bindings")
                   "bindings.*.cells.**", "bindings.*.n_cells", "bindings.*.weight",
                   "bindings.*.lifetime.**", "bindings.*.cells_full.**", "unbound.**",
                   "machine.**", "method.**"),
)

# ``symbol NAME = whatif|compare.a|EACH:ITEM``: a named symbol declared from a transplant
# result: the writer without its row (role), the source row (role-relative or absolute, with the
# prompt's and prefix's sha256), the readers as ``reads`` lists them, the consumer and the
# measured effect, the donor and the run. Labelled numbers and pointers only.
SYMBOL = declare_kind(
    "symbol",
    required=("schema", "name", "role", "row", "consumer", "evidence", "origin"),
    plain_numeric=("role.writer.layer", "role.readers.rows", "role.readers.count",
                   "role.readers.listed.*.row", "role.readers.listed.*.layer", "row.row",
                   "row.token", "row.prompt_rows", "consumer.row", "consumer.indices",
                   *PROCEDURE),
)

# ``sweep PORT rows= layers= = ORIGIN --consumer C``: the position x layer patching table.
# The table itself is a sha256-checked JSON blob (``table``, a ``core.bounded`` pointer);
# the record keeps the base, the top cells, the cost and the procedure of both runs.
SWEEP = declare_kind(
    "sweep",
    required=("schema", "port", "origin", "consumer", "stop", "rows", "layers", "base", "top",
              "table", "cost", "procedure"),
    plain_numeric=("top.*.row", "top.*.layer", "cells.count", *PROCEDURE,
                   *(p.replace("procedure", "origin_procedure") for p in PROCEDURE)),
)

# ``supplied-forecast``: a scalar forecast made by a library
# (nnsight gradient x activation, a transcoder edge, a TL patch) sealed beside mdb's own exact and
# linear terms before the native arm runs. ``supplied`` is the library's number with its
# library, version and the address map it used; ``exact``/``linear`` are mdb's, when computed.
SUPPLIED_FORECAST = declare_kind(
    "supplied-forecast",
    required=("schema", "target", "edit", "supplied", "library", "address_map", "sealed_at"),
    plain_numeric=("target.row", "target.indices", "edit.row", "edit.layer", *PROCEDURE),
)

# Sealed traces, watch hits and circuit maps.
# The payload (a trace's per-step records; a watch's per-step truth values; a map's exact JSON)
# is a sha256-checked JSON blob (``core.bounded.put_json``); the record keeps what a reader
# needs to find and check it: counts, names, predicate texts and the payload's sha256.
TRACE = declare_kind(
    "trace",
    required=("schema", "trace_kind", "count", "payload", "sha256"),
    plain_numeric=("count", "payload.bytes", "payload.tensor.shape.*", "meta.**",
                   "columns.count"),
)

WATCH_HITS = declare_kind(
    "watch-hits",
    required=("schema", "trace", "predicate", "mode", "n", "hits"),
    plain_numeric=("n", "hits", "hits_omitted", "fired_at", "fired_index", "crossings",
                   "undefined", "payload.bytes", "payload.tensor.shape.*"),
)

CIRCUIT_MAP = declare_kind(
    "circuit-map",
    required=("schema", "digest", "slots", "edges", "payload"),
    plain_numeric=("slots.**", "candidate_sets.*.size", "n_items", "payload.bytes",
                   "payload.tensor.shape.*", "table.bytes", "table.tensor.shape.*"),
)

# Debugger objects. ``branches``: named native branches from
# one checkpoint, every arm measured at one consumer against ONE floor, with its edits (origins
# included), holds, kernel path and effect in floors. ``pool``: values collected at one address
# over a prompt set, one per item with its origin, as a sha256-checked blob. Both always carry
# ``custody``.
BRANCHES = declare_kind(
    "branches",
    required=("schema", "name", "at", "consumer", "base", "floor", "arms", "custody"),
    plain_numeric=("at.row", "at.transitions", "at.path_edits.**",
                   "at.path_cells.**", "consumer.row", "consumer.a", "consumer.b",
                   "consumer.i", "arms.*.argmax", "arms.*.edits.**", "arms.*.cells.**",
                   "arms.*.holds.**", "arms.*.stepped.argmax",
                   "base.argmax", "arms_omitted", "n_arms", *PROCEDURE),
)

POOL = declare_kind(
    "pool",
    required=("schema", "name", "address", "items", "items_sha256", "payload", "custody"),
    plain_numeric=("n", "shape.*", "payload.bytes", "payload.tensor.shape.*", "items.**",
                   "labels.**", "items_omitted", "duplicates"),
)

# ``core-file``: a run's prefix (K/V of every layer at a row start, the prompt,
# captured values) written once; the record holds every tensor's sha256 so a reload is checked.
CORE_FILE = declare_kind(
    "core-file",
    required=("schema", "split", "prompt", "shape", "source", "tensors", "custody"),
    plain_numeric=("split.row", "split.tokens", "prompt.tokens", "prompt.length", "shape.**",
                   "procedure.**", "path_edits.**", "post_split_edits", "tensors.count"),
)

# ``checkpoint-state`` (``mdb.engine.checkpoint``): a run's state at a cut as
# content-addressed tensors. The record holds the sha256 of the state document and of every
# tensor part (``tensors.sha256``: packed hex, 60 digests per string), the cut and root
# fingerprints, the prompt digest, the procedure, the lineage and custody.
CHECKPOINT_STATE = declare_kind(
    "checkpoint-state",
    required=("schema", "where", "cut", "root", "history", "prompt", "procedure", "shape",
              "lineage", "recipe", "document", "tensors", "custody"),
    plain_numeric=("cut.transitions", "cut.row", "root.transitions", "root.row", "marks",
                   "stored_cuts", "prompt.tokens", "prompt.length", "shape.**", "recipe.**",
                   "document.bytes", "document.tensor.shape.*", "tensors.count",
                   "lineage.**", *PROCEDURE),
)

# ``each`` over a prompt set: the summary record (``mdb.ops.sets``). Declared here so a reader
# (and ``mdb records migrate``) verifies it without running ``each`` first.
PROMPT_SET = declare_kind(
    "prompt-set",
    required=("set", "line", "items", "statistics"),
    plain_numeric=("items.*.bytes", "items.*.prefill", "items.*.blob.bytes",
                   "items.*.blob.tensor.shape.*", "total", "statistics.n",
                   "items_blob.bytes", "items_blob.tensor.shape.*",
                   "items_omitted", "shard.k", "shard.n", "shard.items", "shard.set_total",
                   "statistics.numeric.*.n", "statistics.numeric.*.agree.count",
                   "statistics.numeric.*.by_authority.*.n",
                   "statistics.numeric.*.by_authority.*.agree.count",
                   "statistics.verdicts.*.counts.*.count",
                   "statistics.omitted.count", "statistics.partial.count"),
)


__all__ = ["BRANCHES", "CHECKPOINT_STATE", "CORE_FILE", "POOL", "CIRCUIT", "CIRCUIT_MAP", "TRACE", "WATCH_HITS", "CIRCUIT_TEST", "FORECAST", "PROCEDURE", "PROMPT_SET", "SUPPLIED_FORECAST", "SWEEP", "SYMBOL", "SYMBOL_TABLE",
           "WHATIF", "procedure"]
