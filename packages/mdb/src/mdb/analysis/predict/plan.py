"""Edit plans: what an edit changes before anything is predicted or measured.

``Edit`` is one edit (address, value, op, mask), ``plan``/``cell_plan`` resolve it against a
run into a ``Plan`` (the edited stops, the consumer row, the rows in between) and ``affected``
lists the stops downstream of it; ``state_digest`` fingerprints the run state a plan was made
on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mdb.core.pointers import seal_digest

from .consumers import Logit, Margin, Refusal
from .rowmodel import _split, producers

OPS = ("replace", "add", "scale")
CELL_OPS = ("replace", "add", "scale", "mix")
CELL_READ = {"k": "kr", "v": "A"}       # mdb.engine.edits.CELL_READ (engine is torch-heavy)
CELL_BOUNDARY = {"k": "kr", "v": "p"}   # mdb.engine.edits.CELL_BOUNDARY


@dataclass(frozen=True)
class Edit:
    """A requested edit at ``address`` (``t<row>.L<i>.<port>``): ``value`` a float or a tensor
    in the port's run shape, ``op`` one of ``replace | add | scale``, ``mask`` an optional bool
    tensor (broadcastable to the port) limiting the op, ``selection``/``source`` the texts it came
    from (recorded verbatim)."""

    address: str
    value: Any
    op: str = "replace"
    mask: Any = None
    selection: str | None = None
    source: str | None = None
    cell: dict[str, Any] | None = None   # {layer, tensor, rows, kv, d}: a state-cell edit
    dose: float | None = None            # mix only
    origin: dict[str, Any] | None = None  # pointer of a value from another run


@dataclass
class Plan:
    """The resolved request: edit site, consumer, the stops each row's edit reaches, and how the
    measurement reaches the edited layer (``pending``: stage now; ``ahead``: run forward to the
    layer; ``rewind``: back by layer boundaries, then forward)."""

    row: int
    label: str
    key: tuple[int, int]
    consumer_row: int
    consumer_label: str
    consumer_key: tuple[int, int]
    consumer_text: str
    margin: Margin | None
    logit: Logit | None
    affected: dict[int, set[str]]
    here: tuple[int, int]
    mode: str
    stage_at: str | None = None  # a cell edit: the cursor it is staged at

    @property
    def edit_stop(self) -> str:
        return f"t{self.row}.{self.label}"

    @property
    def consumer_stop(self) -> str:
        return f"t{self.consumer_row}.{self.consumer_label}"


def state_digest(run: Any) -> str:
    """Digest of what a what-if must leave unchanged: ``Run.checkpoint()`` without its name
    (cursor, cut fingerprint, transition count, staged edits, committed path edits, lookahead,
    numeric scope) and ``Run.status()``."""
    checkpoint = {key: value for key, value in run.checkpoint().items() if key != "name"}
    return seal_digest({"checkpoint": checkpoint, "status": run.status()})


# --------------------------------------------------------------------------- planning


def affected(run: Any, row: int, label: str, last_row: int, *, every_row: bool = False
             ) -> dict[int, set[str]]:
    """Stops of rows ``row..last_row`` whose value an edit at ``t<row>.<label>`` can change: the
    stops downstream of it in its own row, and in each later row the stops downstream of a cache
    row it changed (``L<i>.kr`` reads the key cache, ``L<i>.A`` the value cache) or of a sampled
    token it changed (``emb`` of a row past the prompt). ``every_row``: ``label`` is a cache
    read every later row makes again (a state-cell edit), so it seeds every row."""
    program, layers = run.program, run.adapter.layers
    children: dict[str, list[str]] = {}
    for stop in run.stops():
        for name in producers(program, layers, stop):
            children.setdefault(name, []).append(stop)

    def closure(seeds: set[str]) -> set[str]:
        found, todo = set(seeds), list(seeds)
        while todo:
            for child in children.get(todo.pop(), ()):
                if child not in found:
                    found.add(child)
                    todo.append(child)
        return found

    out = {row: closure({label})}
    keys: set[int] = set()
    values: set[int] = set()
    for j in range(row + 1, last_row + 1):
        previous = out[j - 1]
        keys |= {i for i in range(layers) if f"L{i}.kr" in previous}
        values |= {i for i in range(layers) if f"L{i}.v" in previous}
        seeds = {f"L{i}.kr" for i in keys} | {f"L{i}.A" for i in values}
        if every_row:
            seeds.add(label)
        if "sample" in previous and j >= len(run.tokens):
            seeds.add("emb")
        out[j] = closure(seeds)
    return out


def _consumer(run: Any, consumer: Any) -> tuple[int, str, Margin | None, Logit | None, str]:
    vocab = int(run.adapter.model.config.vocab_size)
    if isinstance(consumer, Margin):
        if not (0 <= consumer.a < vocab and 0 <= consumer.b < vocab) or consumer.a == consumer.b:
            raise Refusal(f"M[a,b] needs two different token ids in 0..{vocab - 1}")
        return consumer.row, "logits", consumer, None, consumer.text
    if isinstance(consumer, Logit):
        if not 0 <= consumer.i < vocab:
            raise Refusal(f"logit index must be in 0..{vocab - 1}")
        return consumer.row, "logits", None, consumer, consumer.text
    key = run.parse(consumer)
    label = run.stops()[key[1]]
    if label in ("start", "sample"):
        raise Refusal(f"{label} is a token id, not a value with a change; use a margin M[a,b] "
                      "or a logit as the consumer")
    return key[0], label, None, None, f"t{key[0]}.{label}"


def _read_ahead(run: Any, layer: int, tensor: str) -> bool:
    """Whether the cursor's row has still to read ``cache.L<layer>.<tensor>`` (an edit staged
    now is realised before that read)."""
    status = run.status()
    here = run.parse(run.where)
    if status["pending_layer"] == layer and status["port"] is not None:
        names = run.program.names
        return names.index(status["port"]) < names.index(CELL_BOUNDARY[tensor])
    return here < run.parse(f"t{here[0]}.L{layer}.{CELL_READ[tensor]}")


def _later_edits(run: Any, row: int, layer: int) -> str | None:
    """A committed edit or cell edit after ``(row, layer)``: rewinding there would drop it."""
    later = [e for e in run.committed_edits() if (int(e["row"]), int(e["layer"])) > (row, layer)]
    later += [e for e in run.committed_cells() if (int(e["row"]), int(e["layer"])) >= (row, layer)]
    if later:
        first = later[0]
        return (f"the committed edit at t{first['row']}.L{first['layer']} ({first['port']}) comes "
                "after the stage point: stepping back to it would drop that edit from the "
                "measured run")
    return None


def cell_plan(run: Any, edit: Edit, consumer: Any) -> Plan:
    """Resolve and check a state-cell what-if without running anything native: where it is
    staged, its first read, the stops it reaches and whether the consumer is among them."""
    if edit.op not in CELL_OPS:
        raise Refusal(f"a cell op is one of {', '.join(CELL_OPS)}")
    cell = edit.cell
    layer, tensor, rows = int(cell["layer"]), cell["tensor"], list(cell["rows"])
    read = f"L{layer}.{CELL_READ[tensor]}"
    row_c, label_c, margin, logit, text = _consumer(run, consumer)
    key_c = run.parse(f"t{row_c}.{label_c}")
    here = run.parse(run.where)
    if key_c > here:
        mode, stage_at = "pending", run.where
        first = here[0] if _read_ahead(run, layer, tensor) else here[0] + 1
        length = int(run.read_cache(layer, tensor, staged=False).shape[2])
        if max(rows) >= length:
            raise Refusal(f"{edit.address}: row {max(rows)} is not in the cache at {run.where} "
                          f"(it holds rows 0..{length - 1})")
    else:
        mode, first = "rewind", row_c
        stage_at = f"t{row_c}.L{layer}.h"
        if max(rows) >= row_c:
            raise Refusal(f"{text} is computed at the cursor and its row t{row_c} reads cache "
                          f"rows 0..{row_c - 1} only: the cell rows {rows} cannot reach it")
        if run.edits or run.cells:
            raise Refusal("the consumer is already computed and edits are staged: reaching the "
                          "stage point means stepping back, which drops the staged edits; commit "
                          "or abort them first")
        conflict = _later_edits(run, row_c, layer)
        if conflict is not None:
            raise Refusal(conflict)
    reach = affected(run, first, read, max(row_c, first), every_row=True)
    if row_c < first or label_c not in reach[row_c]:
        raise Refusal(f"{text} is not downstream of {edit.address} staged at {stage_at}: its "
                      f"first read is t{first}.{read}")
    return Plan(first, read, run.parse(f"t{first}.{read}"), row_c, label_c, key_c, text, margin,
                logit, reach, here, mode, stage_at)


def plan(run: Any, edit: Edit, consumer: Any) -> Plan:
    """Resolve and check a what-if request without running anything native."""
    if edit.cell is not None:
        return cell_plan(run, edit, consumer)
    if edit.op not in OPS:
        raise Refusal(f"op must be one of {', '.join(OPS)}")
    key = run.parse(edit.address)
    label = run.stops()[key[1]]
    if not label.startswith("L"):
        raise Refusal(f"edits apply to layer ports, not {label}")
    spec = run.program.spec(_split(label)[1])
    if not spec.editable:
        raise Refusal(f"port {spec.name} is not editable: {spec.edit}")
    row_c, label_c, margin, logit, text = _consumer(run, consumer)
    key_c = run.parse(f"t{row_c}.{label_c}")
    if key_c <= key:
        raise Refusal(f"{text} is not downstream of the edit at t{key[0]}.{label}: it is "
                      "computed before (or is) the edited port")
    reach = affected(run, key[0], label, row_c)
    if label_c not in reach[row_c]:
        raise Refusal(f"{text} is not downstream of the edit at t{key[0]}.{label}: no path of "
                      "the port program (or of the cache / sampled token) leads from it")
    here = run.parse(run.where)
    status = run.status()
    layer = _split(label)[0]
    entry = run.parse(f"t{key[0]}.L{layer}.h")
    if status["port"] is not None and status["pending_layer"] == layer and here[0] == key[0]:
        mode = "pending"
    elif entry > here:
        mode = "ahead"
    else:
        mode = "rewind"
        if run.edits:
            raise Refusal("the edited layer is already committed and edits are staged: reaching "
                          "it means stepping back, which drops the staged edits; commit or abort "
                          "them first")
        later = [e for e in run.committed_edits()
                 if (int(e["row"]), int(e["layer"])) > (key[0], layer)]
        if later:
            first = later[0]
            raise Refusal(f"the committed edit at t{first['row']}.L{first['layer']}."
                          f"{first['port']} comes after the edited layer: stepping back to it "
                          "would drop that edit from the measured run")
    return Plan(key[0], label, key, row_c, label_c, key_c, text, margin, logit, reach, here,
                mode)


__all__ = ["CELL_OPS", "OPS", "Edit", "Plan", "affected", "cell_plan", "plan", "state_digest"]
