"""The embedding API: attach to an already-loaded Hugging Face causal LM and step it.

    dbg = mdb.attach(model, tokenizer)        # eager attention, eval mode, one sequence
    run = dbg.run("Weather: freezing")        # a port-level Run, cursor at t<last>.L0.h
    run.until("L1.p"); dbg.repl(run)          # or: ctx = dbg.ops(run); dispatch(ctx, ...)

With ``project=`` the debugger is durable: ``attach(model, tok, project="runs/t")`` creates or
reopens an ``mdb.core.project.Project`` and a session bound to the model identity and
execution; ``dbg.checkpoint(run, "pre")`` stores the replay recipe, the edit tensors and the
boundary cut; ``dbg.restart("pre")`` (any later process) rebuilds that cursor with the same cut
fingerprint; ``dbg.export(run, "t3.L1.u")`` returns an occurrence pointer ``mdb.resolve``
turns back into the tensor.

Named runs: ``dbg.run(prompt, name="boiling")`` keeps one live run per name (``runs``; the
default name is ``main``). A state-cell edit of one run can take its value from another:
``cell_value("boiling:cache.L1.v[kv0,row=2]", run=target)`` (or ``boiling:t2.L1.v[kv0]``, the
value row 2 wrote at ``v``; ``kr`` works too) resolves the origin as a live named run, else as a
project session id or durable checkpoint name (restored from its stored cut, else replayed
from the token ids), refuses another model identity, another numeric scope or a row the donor
has not computed, and returns the selected block ``(1, kv, rows, d)`` with its pointer (names
and digests, never the array). A port edit takes ``ORIGIN:ADDR`` the same way (``set
L0.A[h1] = clean:L0.A[h1]``, the clean-to-corrupted activation patch): both go through
``origin_value``.

This module lives in ``mdb.ops`` (the lowest layer that may know the operation registry);
``mdb.attach`` / ``mdb.open_tiny`` / ``mdb.Debugger`` resolve here lazily.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from saturn_pub.values import digest

from mdb.core import index
from mdb.core import recipe as recipes
from mdb.core.address import (
    DEFAULT_GLOBALS,
    AddressError,
    Occurrence,
    Origin,
    StateCell,
    format_address,
    parse,
)
from mdb.core.errors import Refused
from mdb.core.pointers import RecordError, Unresolved, occurrence_pointer
from mdb.core.settings import DEFAULT_SEED
from mdb.engine.edits import CELL_AXES
from mdb.engine.ports import PROGRAMS, config_refusal, program_for, tensor_digest
from mdb.engine.run import ReplayMismatch, Run

from .context import Context


class Debugger:
    """One attached model: its saturn_pub operation-granularity adapter and tokenizer, and with
    a project, the durable session (``project``, ``session_id``). ``live`` is the run this
    debugger made or restarted last (the resolver's ``live`` tier reads its port cache)."""

    def __init__(
        self, model: Any, tokenizer: Any, adapter: Any, *, project: Any = None,
        session_id: str | None = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.adapter = adapter
        self.program = program_for(adapter)
        self.project = project
        self.session_id = session_id
        self.live: Run | None = None
        self.runs: dict[str, Run] = {}
        self.run_checkpoints: dict[str, dict[str, Any]] = {}  # in-memory, of runs not shown
        self.carried_circuits: dict[int, Any] = {}   # id -> circuit, built by an earlier run
        self.imports: dict[str, Imported] = {}  # foreign values (TransformerLens, nnsight, ...)

    # --- foreign values -------------------------------------------------------------------

    def import_values(self, name: str, values: dict[str, Any], *, tokens: Sequence[int],
                      provenance: dict[str, Any] | None = None,
                      model_identity: str | None = None) -> Imported:
        """Register values computed outside mdb (a TransformerLens cache, nnsight saves) as the
        origin ``name``: ``name:cache.L22.v[kv1,row=11]`` and ``name:t11.L22.v[kv1]`` then
        resolve from them for state-cell edits, and ``name:t17.L22.A`` for port edits.

        ``values`` maps occurrence addresses ``t<r>.L<l>.<port>`` to tensors in mdb's layout
        for one row (``mdb.interop`` converts tool layouts). Values are ``supplied``: another
        program computed them (another kernel order, batch shape or weight basis), so mdb never
        labels them ``measured``. ``model_identity`` (when the caller knows it) must equal this
        model's; ``provenance`` (tool, version, hook names, processing) is copied into every
        pointer made from the import.
        """
        name = run_name(name)
        if name in self.runs:
            raise Refused(f"{name!r} names a live run; pick another import name")
        if model_identity is not None and model_identity != self.adapter.model_identity:
            raise Refused(f"{name}: values of another model (identity {str(model_identity)[:16]},"
                          f" attached {str(self.adapter.model_identity)[:16]})")
        imported = Imported(name, self.adapter, self.program, values, list(tokens),
                            dict(provenance or {}))
        self.imports[name] = imported
        return imported

    def port_value(self, text: str, *, run: Run) -> tuple[Any, dict[str, Any]]:
        """The value ``IMPORT:t<r>.L<l>.<port>`` names, whole port (selectors on the value are
        refused: the target's selector picks the elements), checked against the port shape of
        ``run``. Only imports carry port values across runs."""
        try:
            address = parse(text, ports=self.program.names, global_ports=DEFAULT_GLOBALS)
        except AddressError as error:
            raise Refused(f"bad value address {text!r}: {error}") from None
        origin = address.origin
        if origin is None or origin.branch not in self.imports:
            raise Refused(f"{text}: a port value from another origin must name an import "
                          f"(have: {', '.join(sorted(self.imports)) or 'none'}); a value from "
                          "another run goes into a state cell (cache.L<i>.k|v)")
        if not isinstance(address, Occurrence) or address.layer is None:
            raise Refused(f"{text}: a port value is an occurrence t<r>.L<l>.<port>")
        if address.selector.keys or address.selector.tokens:
            raise Refused(f"{text}: name the whole port; the target's selector picks elements")
        imported = self.imports[origin.branch]
        target = f"t{address.token}.L{address.layer}.{address.port}"
        value = imported.read(target)
        want = tuple(run.port_shape(address.port))
        if tuple(value.shape) != want:
            raise Refused(f"{text} has shape {list(value.shape)}; the port has {list(want)}")
        return value.to(run.adapter.dtype), imported.pointer(target, value)

    @property
    def family(self) -> str:
        return self.program.family

    def tokens(self, prompt: str | Sequence[int] | Any) -> list[int]:
        """Token ids of one sequence; text needs the tokenizer, batches are refused."""
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise Refused("text prompts need a tokenizer; attach(model, tokenizer) or pass "
                              "token ids")
            ids = self.tokenizer(prompt)["input_ids"]
        elif hasattr(prompt, "tolist"):
            if getattr(prompt, "ndim", 1) == 2:
                if prompt.shape[0] != 1:
                    raise Refused(f"mdb steps one sequence (batch 1), got batch {prompt.shape[0]}")
                prompt = prompt[0]
            elif getattr(prompt, "ndim", 1) != 1:
                raise Refused("token ids must be one sequence")
            ids = prompt.tolist()
        else:
            ids = list(prompt)
        if ids and isinstance(ids[0], (list, tuple)):
            if len(ids) != 1:
                raise Refused(f"mdb steps one sequence (batch 1), got batch {len(ids)}")
            ids = list(ids[0])
        if not ids:
            raise Refused("the prompt has no tokens")
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in ids):
            raise Refused("token ids must be nonnegative integers")
        if max(ids) >= self.adapter.vocab_size:
            raise Refused(f"token id {max(ids)} is outside the vocabulary "
                          f"({self.adapter.vocab_size})")
        if len(ids) > self.adapter.max_positions:
            raise Refused(f"{len(ids)} tokens exceed max_position_embeddings "
                          f"{self.adapter.max_positions}")
        return [int(t) for t in ids]

    def run(
        self,
        prompt: str | Sequence[int],
        *,
        retain_rows: int | None = None,
        lookahead: str | None = None,
        name: str | None = None,
        prefill: int | None = None,
    ) -> Run:
        """Prefill all but the last token (``prefill=K``: the first ``K``; the later prompt
        rows are stepped with their tokens forced); the cursor starts where the ``start`` op
        leaves it, at ``t<first stepped row>.L0.<first port>`` (this is the one implementation
        of ``start``). The session is built once, under that split.

        ``lookahead`` (``"none"``, the engine default, ``"layer"`` or ``"auto"``) is passed to
        ``Run``.
        ``name`` (a branch name, default ``main``) keeps the run in ``runs`` under that name,
        replacing an earlier run of the same name; other values can then name it as an origin.
        """
        name = run_name(name)
        options: dict[str, Any] = {"retain_rows": retain_rows, "prefill": prefill}
        if lookahead is not None:
            options["lookahead"] = lookahead
        run = Run(self.adapter, self.tokens(prompt), **options)
        run.until(f"L0.{run.program.names[0]}")
        run.name = name
        self._carry_circuits(run)
        self.runs[name] = run
        self.live = run
        return run

    # --- values from another run ----------------------------------------------------------

    def _donor(self, branch: str, *, replay: bool = False) -> tuple[Run, str, str | None]:
        """``(run, via, recipe id)`` standing for origin ``branch``: the live run of that name
        (``via`` ``live``), else the project's latest recipe for that session id or checkpoint
        name, rehydrated from its ``checkpoint-state`` (``checkpoint``), restored from a stored
        boundary cut (``cut``, projects written before checkpoint states) or replayed from the
        token ids (``replay``; always with ``replay=True``: a replayed run holds the
        transitions before its cursor, a rehydrated one those its checkpoint kept)."""
        if branch in self.runs and not replay:
            return self.runs[branch], "live", None
        if self.project is None:
            raise Refused(f"unknown origin {branch!r}: no run of that name (info runs) and no "
                          "project to look a session or checkpoint up in")
        from mdb.core.resolve import recipes_for

        found = recipes_for(self.project, branch, self.session_id)
        if not found:
            raise Refused(f"unknown origin {branch!r}: no run of that name (info runs) and the "
                          "project holds no session or checkpoint of that name")
        recipe = recipes.load(self.project, found[-1])
        recipes.check_binding(recipe, model_identity=self.adapter.model_identity,
                              numeric_scope=self._numeric_scope())
        checkpoint = recipes.to_checkpoint(recipe)
        if not replay:
            from mdb.engine import checkpoint as states

            state = states.find_named(self.project, None, session_id=self.session_id,
                                      cut=recipe["cut"])
            if state is not None:
                recipes.load_tensors(recipe, self.project.store)
                run = states.load_record(self.project, state).run(self.adapter, check=False)
                run.name = None
                return run, "checkpoint", recipe["fingerprint"]
        for session in () if replay else self.project.sessions():
            sid = session["session_id"]
            if recipe["cut"] in self.project.cut_ids(sid):
                root = self.project.load_cut(sid, recipe["cut"])
                return (self._restored(checkpoint, recipe, self.project.store, root), "cut",
                        recipe["fingerprint"])
        return (self._restored(checkpoint, recipe, self.project.store), "replay",
                recipe["fingerprint"])

    def cell_value(self, text: str, *, run: Run) -> tuple[Any, dict[str, Any]]:
        """The value ``ORIGIN:ADDR`` names, for a state-cell edit of ``run``: the selected
        block ``(1, kv, rows, d)`` of a cache cell or of a ``v``/``kr`` occurrence of the run
        ``ORIGIN`` stands for, and its pointer ``{origin, via, address, sha256, shape, dtype,
        where, cut, recipe}``. Refuses (``Refused``) an unknown origin, another model identity
        or numeric scope than ``run``'s, and a row the donor has not computed."""
        try:
            address = parse(text, ports=self.program.names, global_ports=DEFAULT_GLOBALS)
        except AddressError as error:
            raise Refused(f"bad value address {text!r}: {error}") from None
        origin = address.origin
        if origin is None or origin.branch is None:
            raise Refused(f"{text!r} names no run: write ORIGIN:ADDR (a run name, a session id "
                          "or a checkpoint name)")
        if origin.edits:
            raise Refused("an origin with edits (@cut+edit) is not a run; name a run")
        if origin.branch in self.imports:
            imported = self.imports[origin.branch]
            block = cell_block(imported, address, label=origin.branch)
            return block, imported.pointer(format_address(address), block)
        return self.origin_value(origin.branch, format_address(address), run=run,
                                 pick=lambda donor: cell_block(donor, address,
                                                               label=origin.branch))

    def origin_value(self, branch: str, address: str, *, run: Run, pick: Any
                     ) -> tuple[Any, dict[str, Any]]:
        """The one fetch of a value from another run (cell and port edits both use it):
        ``pick(donor)`` reads the selected tensor from the run origin ``branch`` stands for
        (``_donor``: a live named run, else a project session or checkpoint restored from its
        cut or replayed), after refusing another model identity or numeric scope than ``run``'s.
        Reading leaves the donor's cursor and state as they were. Returns the tensor and its
        pointer ``{origin, via, address, sha256, shape, dtype, where, cut, recipe}``."""
        donor, via, recipe = self._donor(branch)
        _same_binding(donor, run, branch)
        try:
            block = pick(donor)
        except NotHeld:
            if via not in ("cut", "checkpoint"):
                raise
            # restored from its cut, the donor starts at its cursor: replay it from the token
            # ids, which computes the transitions before the cursor too
            donor, via, recipe = self._donor(branch, replay=True)
            block = pick(donor)
        pointer = {"origin": branch, "via": via, "address": address,
                   "sha256": tensor_digest(block), "shape": list(block.shape),
                   "dtype": str(block.dtype).removeprefix("torch."), "where": donor.where,
                   "cut": donor.checkpoint(pin=False)["cut"], "recipe": recipe}
        return block, pointer

    # --- durable checkpoints (project=) ---------------------------------------------------

    def _project(self, what: str) -> Any:
        if self.project is None:
            raise Refused(f"{what} needs a project: attach(model, tokenizer, project=PATH) "
                          "(run.checkpoint() keeps an in-memory checkpoint)")
        if self.project.read_only:
            raise Refused(f"{what} needs a writable project")
        return self.project

    def _numeric_scope(self) -> dict[str, Any]:
        return dict(self.adapter.execution.get("numeric_scope") or {})

    def _save_recipe(self, run: Run, name: str | None, *, cut: bool = True) -> dict[str, Any]:
        """Store the recipe of ``run``'s cursor (edit tensors as blobs) and, with ``cut``, its
        boundary cut (a whole native cut: ``checkpoint`` stores the state as a
        ``checkpoint-state`` instead, so K/V is not stored twice)."""
        project = self._project("a durable checkpoint")
        if run.adapter is not self.adapter:
            raise Refused("the run belongs to another attached model")
        checkpoint = run.checkpoint(name)
        boundary = run.session.capture(retain=False)
        if boundary.fingerprint != checkpoint["cut"]:
            raise Refused("the run's session is not at its cursor's boundary cut")
        try:
            recipe = recipes.from_checkpoint(checkpoint, tokens=run.tokens,
                                             layers=self.adapter.layers,
                                             tensors=run.edit_tensors(), store=project.store)
        except RecordError as error:
            raise Refused(f"the checkpoint does not fit one replay recipe: {error}") from error
        recipes.save(project, self.session_id, recipe)
        if cut:
            project.save_cut(self.session_id, boundary)
        return recipe

    def checkpoint(self, run: Run, name: str, *, history: str = "row",
                   holds: str = "rearm") -> dict[str, Any]:
        """Make ``run``'s cursor durable under ``name``: the replay recipe, its edit tensors and
        masks (store blobs), a ``checkpoint`` record and the session cursor, and the state
        itself as a ``checkpoint-state`` record whose tensors are store blobs
        (``engine.checkpoint``; ``state`` in the result is its record id): ``restart`` and
        ``run_from`` rehydrate it with no prefix recompute. No whole native cut is stored
        (projects that hold one from before are still read: ``cut_ids``, ``load_cut``)."""
        if not isinstance(name, str) or not name.strip():
            raise Refused("a durable checkpoint needs a name")
        if holds not in ("rearm", "drop"):
            raise Refused("holds is 'rearm' (default) or 'drop'")
        recipe = self._save_recipe(run, name, cut=False)
        record = recipes.record_checkpoint(self.project, self.session_id, recipe, run=run)
        from mdb.engine import checkpoint as states

        state = states.save(run, project=self.project, session_id=self.session_id, name=name,
                            history=history, holds=holds)
        return {"name": name, "where": recipe["target"]["where"], "cut": recipe["cut"],
                "recipe": recipe["fingerprint"], "record": record["id"],
                "blobs": len(recipes.tensor_pointers(recipe)), "state": state["id"]}

    def checkpoints(self) -> list[dict[str, Any]]:
        """This session's durable checkpoints, oldest first: name, where, cut, recipe and
        ``state``, the record id ``run_from`` takes (None for a checkpoint stored before
        checkpoints held state: ``restart`` replays it)."""
        project = self._project("listing durable checkpoints")
        from mdb.engine import checkpoint as states

        def state(body):
            found = states.find_named(project, body["name"], session_id=self.session_id,
                                      cut=body["cut"])
            return None if found is None else found["id"]

        return [{"name": r["body"]["name"], "where": r["body"]["where"], "cut": r["body"]["cut"],
                 "recipe": r["body"]["recipe"], "state": state(r["body"])}
                for r in recipes.checkpoints(project, self.session_id)]

    def restart(self, name: str, *, replay: bool = False, verify: bool | str = False) -> Run:
        """A new run at the durable checkpoint ``name`` (this session's, else the one other
        session that has it): rehydrated from its stored state when the project holds it (no
        prefix recompute; labelled ``from checkpoint <id>, path unverified``; ``verify=True``
        replays the recipe first and raises ``CheckpointUnverified`` unless it reaches the
        checkpoint, ``verify="report"`` records the result as ``run.core["verified"]``), else
        (or with ``replay``) replayed from the token ids. Same cut fingerprint, same edits,
        either way."""
        project = self._project("restart")
        found = recipes.find_checkpoint(project, name, session_id=self.session_id)
        if found is None:
            raise Refused(f"no durable checkpoint {name!r} in this project "
                          f"(session {self.session_id})")
        from mdb.engine import checkpoint as states

        recipe = recipes.load(project, found["body"]["recipe"])
        state = states.find_named(project, name, session_id=found["session_id"],
                                  cut=found["body"]["cut"])
        if state is not None and not replay:
            # the recipe's refusals first (model identity, numeric scope, its edit blobs), so a
            # rehydrated restart refuses exactly as a replayed one
            recipes.check_binding(recipe, model_identity=self.adapter.model_identity,
                                  numeric_scope=self._numeric_scope())
            recipes.load_tensors(recipe, project.store)
            run = states.load_record(project, state).run(self.adapter, check=False,
                                                         verify=verify)
            run.name = None   # as a replayed restart: not a named run of this debugger
        else:
            run = self.replay(recipe)
        self._carry_circuits(run)
        self.live = run
        return run

    def _carry_circuits(self, run: Run) -> None:
        """Keep the circuit ledger across a new run: the circuits of the run this one replaces
        (the live one) join ``run``'s ledger, so ``circuit show ID`` still reads them and new
        ids continue after them; ``carried_circuits`` holds the ones that belong to an earlier
        run (a circuit record is sealed and independent of the run that built it)."""
        from mdb.analysis.circuits import build as circuits

        if self.live is None or self.live is run:
            return
        earlier = circuits.ledger(self.live)
        circuits.ledger(run).update(earlier)
        self.carried_circuits.update(earlier)

    def replay(self, recipe: dict[str, Any]) -> Run:
        """A new run restored to a replay recipe of this project (``RecipeError`` refusals:
        model identity, numeric scope, missing or corrupt blob, fingerprint mismatch)."""
        return self._restored(recipes.to_checkpoint(recipe), recipe, self._project("replay").store)

    def _restored(self, checkpoint: dict[str, Any], recipe: dict[str, Any], store: Any,
                  root: Any = None) -> Run:
        recipes.check_binding(recipe, model_identity=self.adapter.model_identity,
                              numeric_scope=self._numeric_scope())
        tensors = recipes.load_tensors(recipe, store)
        tokens = recipes.load_tokens(recipe, store)
        transitions = checkpoint["transitions"] if root is not None else 0
        run = Run(self.adapter, tokens, lookahead=recipe["lookahead"] if root is None else "none",
                  root=root, root_transitions=transitions)
        run.hold(tensors)
        try:
            run.restore(checkpoint)
        except ReplayMismatch as error:
            raise recipes.fingerprint_mismatch(recipe, error.expected, error.reached) from error
        return run

    # --- occurrence pointers --------------------------------------------------------------

    def export(self, run: Run, target: str, *, keep: bool = False) -> dict[str, Any]:
        """An occurrence pointer to the value at ``target`` (a computed address of ``run``).

        The pointer names the address (origin: this session), the stored recipe of ``run``'s
        cursor, the transition and the boundary cut the value comes from, and the value's
        shape, dtype, payload sha256 and authority (``Run.read_info``). With ``keep`` the value
        is also stored as a blob and indexed, so ``mdb.resolve`` answers without a model.
        """
        project = self._project("export")
        try:
            where = run.address(run.parse(target))
            origin = run.origin_of(target)
            address = parse(where, ports=self.program.names)
        except (ValueError, AddressError) as error:
            raise Refused(f"cannot export {target!r}: {error}") from error
        info = run.read_info(target)
        if info["state"] != "resolved":
            raise Refused(f"the value at {where} is {info['state']}: {info['reason']}")
        value = run.read(target)
        recipe = self._save_recipe(run, None)
        address = replace(address, origin=Origin(branch=self.session_id))
        pointer = occurrence_pointer(
            address, program="stepped", shape=list(value.shape),
            dtype=str(value.dtype).removeprefix("torch."), sha256=tensor_digest(value),
            recipe=recipe["fingerprint"], event=origin["transitions"], cut=origin["cut"],
            authority=info["authority"])
        if keep:
            blob = project.store.put_tensor(value)["ref"]
            try:
                index.index_occurrence(project, self.session_id, pointer["address"],
                                       layers=self.adapter.layers, recipe_id=recipe["fingerprint"],
                                       event_id=origin["transitions"], cut_id=origin["cut"],
                                       blob_id=blob)
            except RecordError as error:
                raise Refused(f"cannot index {where}: {error}") from error
        return pointer

    def live_occurrence(self, checkpoint: dict[str, Any]) -> tuple[Any, str | None]:
        """The resolver's ``live`` tier: the value at ``checkpoint["where"]`` from the live run's
        port cache (nothing is computed), when that run reached it from the same cut with the
        same layer edits. ``Unresolved`` otherwise."""
        run, where = self.live, checkpoint["where"]
        if run is None:
            raise Unresolved("no live run")
        if digest(run.tokens) != checkpoint["prompt_sha256"]:
            raise Unresolved("the live run has another prompt")
        try:
            origin = run.origin_of(where)
        except ValueError as error:
            raise Unresolved(f"the live run has not computed {where}: {error}") from error
        same = (origin["cut"], origin["transitions"], origin["port"]) == (
            checkpoint["cut"], checkpoint["transitions"], checkpoint["port"])
        if not same or (origin["port"] is not None and origin["edits"] != checkpoint["edits"]):
            raise Unresolved("the live run reached this address from another state")
        row, label = where.split(".", 1)
        value = (run.row_captures(int(row[1:])) or {}).get(label)
        if value is None:
            raise Unresolved(f"{where} is not in the live run's port cache")
        return value, run.read_info(where)["authority"]

    def compute_occurrence(
        self, checkpoint: dict[str, Any], recipe: dict[str, Any], store: Any, *, root: Any = None,
    ) -> tuple[Any, str | None]:
        """The resolver's ``cut`` (``root`` a stored boundary cut: one read-only probe) and
        ``replay`` (``root`` None: replay from the token ids) tiers: the value at the cursor of
        ``checkpoint`` (``mdb.core.recipe.occurrence_checkpoint``) and its authority."""
        try:
            run = self._restored(checkpoint, recipe, store, root)
        except Refused:
            raise
        except ValueError as error:   # another execution, an address with no stop, ...
            raise Unresolved(str(error)) from error
        return run.read(), run.read_info()["authority"]

    def ops(self, run: Run | None = None):
        """A context for ``mdb.ops.dispatch`` bound to this model (and ``run``, if given)."""
        return Context(self, run)

    def each(self, prompts: Any, line: str, *, at: str | None = None, keep: bool = False,
             ctx: Context | None = None, prefill: int | str | None = None,
             shard: str | None = None, core: Any = None) -> Any:
        """Run one op line on every prompt of a set (``mdb.ops.sets``): ``prompts`` is the name
        of a loaded set, a JSONL path (a ``str`` ending in ``.jsonl``) or a list of item dicts
        (kept as the set ``inline``). ``prefill``: each item's split (``K`` or ``"@ROLE"``,
        bound per item); ``shard``: ``"K/N"``, the K-th of N contiguous parts of the set.
        ``core``: a checkpoint (path, record id, loaded) the items with no ``core`` (item key,
        alias ``from``), ``prompt`` or ``tokens`` of their own are rehydrated from instead of
        started; an item with its own prompt starts from it, and a pair donor is never
        rehydrated from the set's ``core``. Returns
        ``EachResult(summary, results, statistics)``; the live run
        and its cursor are left as they were."""
        from .sets import define, load, run_each

        if isinstance(prompts, str) and prompts.endswith(".jsonl"):
            prompts = load(self, "file", prompts).name
        elif not isinstance(prompts, str):
            rows = list(prompts)
            if core is not None:   # an item with no prompt of its own runs from ``core``
                rows = [dict(r, core=core) if isinstance(r, dict) and not (
                    {"prompt", "tokens", "core", "from"} & set(r)) else r for r in rows]
            prompts = define(self, "inline", rows).name
        return run_each(ctx if ctx is not None else self.ops(self.live), prompts, line, at=at,
                        keep=keep, prefill=None if prefill is None else str(prefill),
                        shard=shard, core=core)

    # --- debugger objects: branches, pools, custody --------------------------------------

    def branches(self, run: Run, consumer: Any, **options: Any) -> Any:
        """Named native branches of ``run`` from one checkpoint (``analysis.measure.branches``)."""
        from mdb.analysis.measure.branches import Branches

        return Branches(run, consumer, **options)

    def pool(self, items: Sequence[dict[str, Any]], address: str, **options: Any) -> Any:
        """A value pool collected at ``address`` over ``items``
        (``analysis.measure.pools.collect``)."""
        from mdb.analysis.measure.pools import collect

        return collect(self, items, address, **options)

    def run_from(self, core: Any, *, name: str | None = None, check: bool = True,
                 lookahead: str | None = None, replica: bool = False,
                 verify: bool | str = False, root: Any = None, store: Any = None) -> Run:
        """A run of this debugger's model from a checkpoint (``engine.checkpoint``): ``core`` is
        a file path, a record id (or unique prefix) of this debugger's project or of the
        checkpoint store (``store``, else ``[storage] checkpoint_store``: fetched into the
        project, or the local cache project when none is attached), a durable
        ``Run.checkpoint(durable=...)`` result or a loaded checkpoint; a legacy v1 core file
        loads too. The state at the checkpoint's cursor is rehydrated (no prefix recompute),
        bit-identical on the same model and execution; another dtype, device or weights is
        refused unless ``replica=True`` (a labelled replica, null-checked as
        ``run.core_check``). Every value and record of the run says ``from checkpoint <id>,
        path unverified`` until ``run.verify()``. ``verify=True``: replay the recipe from the
        lineage root first (``root``: a run or checkpoint, for a lineage rooted at another
        checkpoint) and raise ``CheckpointUnverified`` unless it reaches the checkpoint's
        fingerprint; ``verify="report"``: record the result as ``run.core["verified"]``
        (measured) and never raise."""
        loaded = self.load_checkpoint(core, store=store)
        run = loaded.run(self.adapter, lookahead=lookahead, check=check,
                         name=run_name(name or "core"), replica=replica, verify=verify,
                         root=root)
        self._carry_circuits(run)
        self.runs[run.name] = run
        self.live = run
        return run

    def export_bundle(self, name: str, path: Any) -> dict[str, Any]:
        """Write durable checkpoint ``name`` and the records that reference it to the directory
        ``path`` (``engine.bundle``); another project imports it with ``import_bundle`` or
        ``start from=PATH``. Returns the manifest."""
        from mdb.engine import bundle

        try:
            return bundle.write(self._project("export"), name, path, session_id=self.session_id)
        except ValueError as error:
            raise Refused(str(error)) from error

    def import_bundle(self, path: Any) -> dict[str, Any]:
        """Import the bundle at ``path`` into this debugger's project; returns its
        checkpoint-state record (``start from=NAME`` and ``restart NAME`` then find it)."""
        from mdb.engine import bundle

        try:
            return bundle.read(self._project("import"), path)
        except ValueError as error:
            raise Refused(str(error)) from error

    def load_checkpoint(self, ref: Any, *, store: Any = None) -> Any:
        """The checkpoint ``ref`` names (``run_from``), read and checked, not yet run; a record
        id this project lacks comes from ``store`` (else ``[storage] checkpoint_store``)."""
        from mdb.engine import checkpoint as states

        try:
            return states.load(ref, project=self.project, store=store)
        except FileNotFoundError as error:
            raise Refused(f"no checkpoint file {ref}") from error

    @staticmethod
    def custody(*, script: Any = None, prereg: Any = None, kernel_path: str | None = None,
                note: str | None = None) -> dict[str, Any]:
        """Declare record custody for this process (``core.custody.declare``): every record
        sealed from now on carries the script and prereg sha256, library versions and kernel
        path."""
        from mdb.core import custody

        return custody.declare(script=script, prereg=prereg, kernel_path=kernel_path, note=note)

    @staticmethod
    def records_to(path: Any = None, *, append: bool | None = None,
                   payloads: bool | None = None) -> Any:
        """Append every record sealed from now on to ``path`` (JSONL; ``core.custody.Sink``):
        records persist with no project attached. No path, a directory (existing, a trailing
        ``/``, or a suffix-less name) or ``{run}`` in the name gives a unique per-process/job file; an existing file another run wrote needs
        ``append=True``. Pointer payloads with no store (compact ``Branches`` arms) are written
        to the sink too (``Sink.load_json``). Arguments left as None take ``[records]`` of the
        config (``core.custody.records_to``)."""
        from mdb.core import custody

        return custody.records_to(path, append=append, payloads=payloads)

    def repl(self, run: Run | None = None, **options: Any) -> int:
        """Interactive gdb-style REPL on this model; returns when the user quits."""
        from mdb.repl.shell import Shell  # sanctioned upward import: Debugger.repl convenience

        return Shell(self.ops(run), **options).loop()


class NotHeld(Refused):
    """A value the donor run does not hold at its cursor (not computed yet, or before the
    transitions it holds); ``Debugger.origin_value`` retries a donor restored from its cut by
    replay before refusing."""


class _ImportAdapter:
    """The dimensions ``cell_block`` needs, from the attached model's adapter."""

    def __init__(self, adapter: Any):
        self.head_dim = adapter.head_dim
        self.layers = adapter.layers
        self.num_kv_heads = adapter.num_kv_heads
        self.model_identity = adapter.model_identity


# ports whose values do not depend on TransformerLens weight processing (fold_ln, centring,
# value-bias folding): only the attention weights. Every other port is in another basis.
BASIS_FREE_PORTS = ("p",)


class Imported:
    """Values computed by another tool, standing in for a donor run (``cell_block`` reads it
    like a ``Run``: ``read``, ``read_cache``, ``adapter``, ``where``). Keys are occurrence
    addresses ``t<r>.L<l>.<port>`` in mdb's single-row layout; ``kr`` of row ``r`` holds the
    rotated keys of rows ``0..r`` (as mdb's ``kr`` does)."""

    def __init__(self, name: str, adapter: Any, program: Any, values: dict[str, Any],
                 tokens: list[int], provenance: dict[str, Any]):
        self.name = name
        self.adapter = _ImportAdapter(adapter)
        self.tokens = tokens
        # records hold no bare numbers: provenance is descriptive text and flags
        self.provenance = {str(k): v if isinstance(v, (bool, str)) or v is None else str(v)
                           for k, v in provenance.items()}
        processed = bool(provenance.get("processed"))
        self.values: dict[str, Any] = {}
        for key, value in values.items():
            try:
                address = parse(key, ports=program.names, global_ports=DEFAULT_GLOBALS)
            except AddressError as error:
                raise Refused(f"import {name}: bad address {key!r}: {error}") from None
            if not isinstance(address, Occurrence) or address.layer is None or address.origin:
                raise Refused(f"import {name}: {key!r} is not t<r>.L<l>.<port>")
            if processed and address.port not in BASIS_FREE_PORTS:
                raise Refused(
                    f"import {name}: {key} comes from weight-processed TransformerLens "
                    "(fold_ln / centring / value-bias folding put it in another basis); import "
                    "values from an unprocessed bridge (boot_transformers without "
                    "enable_compatibility_mode, or no_processing=True)")
            if not 0 <= address.layer < self.adapter.layers:
                raise Refused(f"import {name}: no layer {address.layer}")
            self.values[f"t{address.token}.L{address.layer}.{address.port}"] = value.detach()
        self.where = f"import {name} ({len(self.values)} values)"

    def read(self, target: str) -> Any:
        try:
            return self.values[target]
        except KeyError:
            raise ValueError(f"import {self.name} holds no {target}") from None

    def read_cache(self, layer: int, kind: str) -> Any:
        """The cache of ``layer`` as the import's last row would read it: value rows stacked
        from ``t<r>.L<l>.v``; keys from the last row's ``kr`` (rotated, rows 0..last)."""
        import torch

        kv, head_dim = self.adapter.num_kv_heads, self.adapter.head_dim
        if kind == "k":
            rows = sorted(int(k[1:].split(".")[0]) for k in self.values
                          if k.endswith(f".L{layer}.kr"))
            if not rows:
                raise Refused(f"import {self.name} holds no kr of layer {layer}")
            return self.values[f"t{rows[-1]}.L{layer}.kr"]
        rows = sorted(int(k[1:].split(".")[0]) for k in self.values
                      if k.endswith(f".L{layer}.v"))
        if not rows or rows != list(range(len(rows))):
            raise Refused(f"import {self.name} needs v of rows 0..n of layer {layer} for a "
                          f"cache cell (has rows {rows[:8]})")
        return torch.cat([self.values[f"t{r}.L{layer}.v"].reshape(1, 1, kv, head_dim)
                          .transpose(1, 2) for r in rows], dim=2)

    def pointer(self, address: str, value: Any) -> dict[str, Any]:
        return {"origin": self.name, "via": "import", "address": address,
                "sha256": tensor_digest(value), "shape": list(value.shape),
                "dtype": str(value.dtype).removeprefix("torch."), "where": self.where,
                "cut": None, "recipe": None, "authority": "supplied",
                "provenance": dict(self.provenance)}


def run_name(name: str | None) -> str:
    """A run name (default ``main``): a branch name, so ``NAME:ADDR`` can name a value of it."""
    if name is None:
        return "main"
    try:
        Origin(branch=name)
    except AddressError as error:
        raise Refused(f"run name {name!r} is not a branch name: {error}") from None
    return name


def _same_binding(donor: Run, run: Run, label: str) -> None:
    """Refuse a donor run of another model identity or numeric scope, naming what differs."""
    if donor.adapter.model_identity != run.adapter.model_identity:
        raise Refused(f"{label}: another model (identity {str(donor.adapter.model_identity)[:16]}"
                      f", this run {str(run.adapter.model_identity)[:16]})")
    mine, theirs = run._numeric_scope(), donor._numeric_scope()
    differing = sorted(k for k in set(mine) | set(theirs) if mine.get(k) != theirs.get(k))
    if differing:
        detail = ", ".join(f"{k}: {label} {theirs.get(k)!r}, this run {mine.get(k)!r}"
                           for k in differing)
        raise Refused(f"{label}: another numeric scope ({detail})")


def cell_block(run: Run, address: Any, *, label: str | None = None) -> Any:
    """The block ``(1, kv, rows, d)`` an address of ``run`` selects, for a state-cell value:
    a cache cell ``cache.L<l>.k|v[kv,row,d]`` as the next read sees it, or the key (``kr``) or
    value (``v``) row ``t<r>.L<l>`` wrote (one row; ``k`` is before RoPE and is refused)."""
    from mdb.engine import breakpoints as bp

    label = label or "this run"
    head_dim = run.adapter.head_dim
    if isinstance(address, StateCell):
        if not 0 <= address.layer < run.adapter.layers:
            raise Refused(f"{label}: no layer {address.layer}")
        value = run.read_cache(address.layer, address.tensor)
        row = None
        keys = dict(address.selector.keys)
        wanted = keys.get("row")
        length = int(value.shape[2])
        top = (wanted.stop - 1 if hasattr(wanted, "stop") else max(wanted.values)
               if hasattr(wanted, "values") else wanted)
        if top is not None and top >= length:
            raise Refused(f"{label} has not computed row {top} of cache.L{address.layer}."
                          f"{address.tensor} (it holds rows 0..{length - 1} at {run.where})")
    elif isinstance(address, Occurrence) and address.layer is not None:
        if address.port not in ("v", "kr"):
            raise Refused(f"a cell value comes from a cache cell or a v/kr occurrence, not "
                          f"{address.port}" + (" (k is before RoPE; the cache holds kr)"
                                               if address.port in ("k", "kn") else ""))
        target = f"t{address.token}.L{address.layer}.{address.port}"
        try:
            found = run.read(target)
        except ValueError as error:
            raise NotHeld(f"{label} has not computed {target}: {error}") from None
        kv_heads = run.adapter.num_kv_heads
        if address.port == "v":
            value = found.reshape(1, 1, kv_heads, head_dim).transpose(1, 2)
        else:
            value = found[:, :, address.token:address.token + 1, :]
        row = address.token
    else:
        raise Refused(f"a cell value is a cache cell or a v/kr occurrence, not "
                      f"{format_address(address)}")
    try:
        picks = bp.plan(CELL_AXES, list(value.shape), address.selector, head_dim=head_dim,
                        row=row)
    except (bp.SelectionError, bp.SelectionRange) as error:
        raise Refused(f"{label}: {error}") from None
    import torch

    out = value
    for axis, pick in enumerate(picks):
        if pick is not None:
            out = out.index_select(axis, torch.tensor(list(pick), dtype=torch.long,
                                                      device=out.device))
    return out.detach().clone()


def attach(
    model: Any, tokenizer: Any = None, *, project: Any = None, session: str | None = None
) -> Debugger:
    """Attach to a loaded Hugging Face causal LM (a family of ``engine.ports.FAMILIES``: Qwen2,
    Qwen3, Llama, Mistral; eager attention, eval mode).

    ``project`` (a path, or an ``mdb.core.project.Project``) makes the debugger durable: the
    project is created or reopened and the session ``session`` is opened, bound to the model
    identity and execution. The default session id is the family plus a digest of both, so a
    later process attaching the same model under the same numeric scope reopens it.

    ``project`` None: the configured ``[project] dir`` (``mdb.core.settings``), if any;
    ``project=False``: no project whatever the config says. ``session`` None: the configured
    ``[project] session`` when a project is attached (``auto`` = the default id).
    """
    config = getattr(model, "config", None)
    if config is None or not hasattr(model, "parameters"):
        raise Refused("attach needs a loaded Hugging Face causal LM (a model with .config)")
    family = getattr(config, "model_type", None)
    if family not in PROGRAMS:
        raise Refused(
            f"no port program for model_type {family!r}; supported: {', '.join(sorted(PROGRAMS))}"
        )
    refusal = config_refusal(family, config)
    if refusal is not None:
        raise Refused(f"cannot attach: {refusal}")
    implementation = getattr(config, "_attn_implementation", None)
    if implementation != "eager":
        raise Refused(
            f"attention implementation is {implementation!r}; port stepping needs eager "
            "attention: load with from_pretrained(..., attn_implementation='eager')"
        )
    wrapped = [name for name, _ in model.named_modules() if name.endswith("_original_component")]
    if wrapped:
        raise Refused(
            f"the module tree was rewritten by a TransformerLens bridge ({len(wrapped)} wrapped "
            f"modules, e.g. {wrapped[0]!r}); port hooks would not see native attention. Attach "
            "before bridging, or bridge mdb.interop.tl.shared_clone(model) (same weights)")
    patched = [name for name, module in model.named_modules() if _rewritten_forward(module)]
    if patched:
        raise Refused(
            f"{len(patched)} module(s) run a rewritten forward (e.g. {patched[0]!r}), as "
            "nnsight's .source leaves behind; mdb's attention interceptor would not run there. "
            "Hand the tool mdb.interop.clone.shared_clone(model) (same weights)")
    training = [name or "<model>" for name, module in model.named_modules() if module.training]
    if training:
        raise Refused(
            f"{len(training)} sub-module(s) are in training mode (dropout), e.g. "
            f"{training[0]!r}; call model.eval() first (attach never changes your model)"
        )
    from saturn_pub.adapters.decoder import DecoderAdapter

    from mdb.core import settings

    if project is False:
        project = None
    elif project is None:
        project = settings.value("project.dir")
    if project is not None and session is None:
        configured = settings.value("project.session")
        session = None if configured == "auto" else configured
    try:
        adapter = DecoderAdapter(model, granularity="operation")
    except ValueError as error:
        raise Refused(f"cannot attach: {error}") from error
    if project is None:
        if session is not None:
            raise Refused("session= names a session of a project; pass project= too")
        return Debugger(model, tokenizer, adapter)
    return _durable(model, tokenizer, adapter, project, session)


def _rewritten_forward(module: Any) -> bool:
    """``engine.ports.rewritten_forward`` (one rule for attach and for every layer step)."""
    from mdb.engine.ports import rewritten_forward

    return rewritten_forward(module)


def _durable(model: Any, tokenizer: Any, adapter: Any, project: Any, session: str | None):
    """The debugger of ``attach(..., project=)``: open the project and the session."""
    from mdb.core.project import Project, ProjectError

    if session is None:
        binding = {"model_identity": adapter.model_identity, "execution": adapter.execution}
        session = f"{program_for(adapter).family}-{digest(binding)[:12]}"
    try:
        Origin(branch=session)   # a session id is an address origin: a branch name
    except AddressError as error:
        raise Refused(f"session id {session!r} is not a branch name: {error}") from error
    try:
        opened = project if isinstance(project, Project) else Project(project)
        opened.open_session(session, model_identity=adapter.model_identity,
                            execution=adapter.execution)
    except (ProjectError, OSError) as error:
        raise Refused(f"cannot open project {project}: {error}") from error
    return Debugger(model, tokenizer, adapter, project=opened, session_id=session)


def open_tiny(family: str = "qwen2", dtype: str | None = None, *, seed: int = DEFAULT_SEED,
              project: Any = None, session: str | None = None,
              device: str | None = None) -> Debugger:
    """A random tiny eager model (no tokenizer) for demos and tests, built on the CPU and moved
    to ``device`` (the device is recorded in every record's execution). ``dtype``, ``device``,
    ``project`` and ``session`` left as None take the configured values (``attach``)."""
    return attach(_tiny(family, dtype, seed, device), project=project, session=session)


def _tiny(family: str, dtype: str | None, seed: int, device: str | None = None) -> Any:
    from mdb.core import settings
    from mdb.engine.models import tiny_model

    device = settings.value("model.device", device)
    model = tiny_model(family, settings.value("model.dtype", dtype), seed=seed)
    if str(device) != "cpu":
        from mdb.engine.models import check_device

        model = model.to(check_device(device))
    return model
