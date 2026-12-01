# Changelog

All notable changes to `model-debugger` (packages/mdb, import and command `mdb`; the distribution was named `mdb-runtime` before 0.4.0). The version number is set by the owner. Entries before 0.4.0 use the names of their time (`mdb-runtime`, `saturn-pub`, `saturn_pub`).

## [Unreleased]

## [0.4.0] — 2026-11-30

The first release on PyPI.

### Changed (breaking)

- The distribution is renamed `mdb-runtime` → `model-debugger`. The import name and the command
  stay `mdb`; the entry-point groups plug-ins register against (`mdb.lanes`,
  `mdb.lanes.exports`, `mdb.sinks`) are unchanged.
- The Saturn runtime it depends on is renamed `saturn-pub` → `model-runtime` (import
  `saturn_pub` → `saturn`, see the root `CHANGELOG.md` 0.5.0); mdb requires
  `model-runtime>=0.5.0,<0.6`. Code that imported `saturn_pub` next to mdb must import `saturn`.
- Custody blocks name the Saturn library by its import name, so new records list
  `libraries["saturn"]` where 0.3.x records list `libraries["saturn_pub"]`. Record schemas and
  ids are otherwise unchanged; records written by 0.3.x read and verify as before. The
  annotation session binding (`"family": "saturn-pub"`) and the graph's
  `native_format: "saturn-pub"` label are stored identities and keep their spelling.
- The `mrun` extra is removed, and `diffusion` / `all` no longer install mrun-pub: they were Git
  dependencies, which PyPI refuses. Install the client yourself when you need it:
  `pip install "mrun-pub @ git+https://github.com/JHollenb/mrun-pub"`.

### Added

- The wheel carries the built web viewer (`mdb serve` shows it without a checkout build), and
  wheel and sdist carry `LICENSE` and `NOTICE` (the 0.3.x wheel had no license file). The
  metadata has project URLs.

Migration:

```sh
pip uninstall saturn-pub mdb-runtime
pip install "model-debugger[autoregressive]"     # mdb alone needs no separate model-runtime install
```

- `import saturn_pub` → `import saturn` (and every `saturn_pub.x` → `saturn.x`, including
  `python -m saturn_pub.cli` → `python -m saturn.cli`).
- The `saturn-pub` command → `saturn` (`saturn debug`, `saturn inspect`, `saturn route`).
- `mdb-runtime[...]` → `model-debugger[...]` in requirements; `saturn-pub` → `model-runtime`.

### Added (written before the version was set)

- Llama checkpoints with `rope_type: "llama3"` (Llama-3.x). Port stepping needed no change
  because RoPE runs inside the native attention, and `attach` accepts them once saturn-pub's
  adapter does. The analysis code that rebuilds RoPE now handles them too:
  `finite.rope_inv_freq` (and `rope_matrix`, `rope_rotate`, `rope_relative`, `rope_score_pairs`)
  take `llama3=` parameters and apply transformers' `_compute_llama3_parameters` rule in float64.
  `explain` uses that rule for `qr`/`kr`, and the forecast row model reads the model's `inv_freq`
  buffer as before. Other scaled RoPE types are still refused (`attach`, `explain`, `forecast`).
  Measured on the developers' GPU: Llama-3.2-1B selfcheck passed in fp32 and bf16 (README,
  Measured on a real model).

## [0.3.1] — 2026-11-30

Features and fixes on top of 0.3.0. Two changes under "Changed (breaking)": one op-result key
is renamed, and records that carry the SiLU rounding bound get new ids.

### Changed (breaking)

- The `checkpoint` op's `durable.blobs` is renamed `durable.edit_blobs` (it counted the
  recipe's edit tensors, not the state's blobs) and `durable.record` (the stored state's record
  id) is added. This breaks a caller that reads `durable["blobs"]` from the op result: `mdb
  engine --json` output and the `mdb serve` route `POST /api/v1/s/{sid}/op`. Migration: read
  `durable["edit_blobs"]`. The Python `Debugger.checkpoint()` return value is unchanged (it
  still has `blobs`).
- Record ids: a record that carries the SiLU rounding bound (what-if forecast records among
  them) gets a new id for the same inputs, because every SiLU stage bound now adds absolute terms
  (about 5e-37 in total, plus half the model dtype's subnormal spacing for bf16/fp16; Fixed,
  below). Native and measured values are unchanged; a per-stage verdict changes only where
  native SiLU underflows to zero, which the old bound reported as outside. Records written by
  0.3.0 are not rewritten.

### Added

- `compare A B ... path=true` and `sweep ... path=true`: `paths.paired` per edit side (A, B,
  A+B) or per cell: `path-diverged` with the total and frozen-selection effects (sweep: tables
  `path_diverged` and `frozen_delta`, about 3x the cells' layer calls, one origin). Requests
  `mdb-verdict-path-diverged`.
- `export NAME to=DIR` (was "not built yet"), `Debugger.export_bundle` / `import_bundle`: a
  durable checkpoint, its recipe and the project records that name its state record id, as one
  directory; `start from=DIR` in another project imports it and starts there (`engine.bundle`).
  The web console and the op route refuse `export` (it writes a directory on the server).
- `whatif ADDR donors=A,B,C|PATTERN --consumer C [path=true]`: one measurement per donor run's
  value at ADDR, pooled (`donors.whatif`; a cache cell goes to `donors.whatif_cells`). Request
  `mdb-donors-whatif-cache-cells`.

### Changed (messages, help and docs)

- `mdb WORD` without the lanes plug-in says the word is an unknown verb and lists the verbs;
  only a verb the plug-in declares blames the missing plug-in. The same for `mdb.<name>`.
- `mdb --help` shows `mdb serve --project DIR` (required unless a config file sets
  `[project] dir`), as the command enforces.
- `mdb config init` lists `records.plugins`; a project file that sets a user-only key is
  refused with that key's reason (for `records.plugins`: it would run plug-in code the project
  names; the message used to say every such key named files or hosts).
- `whatif`: `--consumer C` is the documented form in `help`, the usage error and the docs
  (`consumer=C` still parses).
- `help record` says it is interactive only (refused inside `--script`, init files, `source`).
- `help why` (and a typed `why`) point at `explain`, `backtrace`, `reads` and `circuit`.
- docs: INSTALL.md says a pip install from Git has no web viewer and how to build one (the
  `mdb serve` startup notice and `/api/v1` view-availability reason point there); a first
  real-model CPU session (docs/REAL-MODEL-CPU.md); the README points 0.2 analysis import paths
  at the 0.3.0 module map and names the Python calls by their full paths.

### Fixed

- `reads(..., causal=True)` (and any what-if stage check) on a model whose attention mask is
  installed outside the adapter (e.g. `bridge.attach_mask`) no longer raises `RecordError('a
  numeric claim needs a finite number')`: a stage whose native value differs from its identity
  by a non-finite amount is unchecked, and the emulated parting is `unresolved` with the reason.
  The row model still assumes every cached source is visible; the adapter still steps with
  `attention_mask=None` (request `mdb-reads-causal-masked-recorderror`).
- REPL with a project attached: `checkpoints` / `info checkpoints` list the project's durable
  checkpoints (name, cursor, record id) in a later process, not only this process's in-memory
  ones; `checkpoint NAME` prints the record id of the stored state; `start from=NAME` resolves
  a checkpoint name of the project. In Python, `engine.checkpoint.load(NAME, project=...)`
  takes a checkpoint name and `Debugger.checkpoints()` rows carry `state` (the record id
  `run_from` takes). The op-result key rename is under Changed (breaking), above.
- The SiLU rounding bound had no absolute term: where float32 `exp(-g)` overflows (g below
  -88.72) native SiLU is -0 while the exact value is up to 2.6e-37, so a per-stage check
  reported that stage outside its bound by a ratio of 256 (seen as `275/276 ... outside:
  t4.L27.sg by 3.71e-42` on Qwen3-0.6B bf16). The bound now adds the overflow, float32
  underflow and cast underflow terms. The softmax "beyond float64" note no longer prints an
  unreadable `1e2.67e+142`. Record ids that carry the bound change (Changed (breaking),
  above).
- `print logits top=K` ranks by value (the largest logits, shown as `top:`); other ports still
  rank by magnitude (`top |v|:`). The result carries `rank` (`value` or `magnitude`).
- A model name or directory whose checkpoint has a config.json but no weight files (a cache
  entry left by a config lookup) is refused by name instead of failing inside transformers.
- `mdb serve`: SIGTERM/SIGINT interrupt a running live op, so its request ends at once;
  before, uvicorn's graceful shutdown waited for it (up to its 5 s timeout), which looked like
  an ignored SIGTERM.
- `info runs` says `N prompt tokens` (the prompt; `where` lists every token in context).

## [0.3.0] — 2026-11-29

The `mdb.analysis` layout and the research split below break 0.2 import paths.

### Breaking: `mdb.analysis` layout

`mdb.analysis` is split into six sublayers, each importing only from the ones before it:
`numerics < predict < measure < circuits < symbols < features`
(`tests/test_import_contract.py` checks this). This is a clean break: the old module paths are
gone and nothing re-exports them. Functions, classes and records are unchanged. Record ids
change only where a record carries the script's sha256 and the script changed (examples:
import lines, plus one `symbols.declare` call in example 05).
`import mdb.analysis` still does not import torch. It exports `IDENTITIES`, `IdentityResult`,
`list_identities`, `f64`, `floors`, `margin_floor`, `Logit`, `Margin`, `Refusal`, `edit`,
`readout`, `Binding`, `Candidates`, `component_binding`, `component_table`, `open_set` and the six
sublayers.

### Changed: module paths

Each entry is old `mdb.analysis.X` → new module under `mdb.analysis`.

- `finite` → `numerics.finite`; the labels, `f64`, `f64_at`, `num` and `premise` →
  `numerics.labels`.
- `accumulation`, `verdict`, `stability`, `units`, `summary`, `why_frames` →
  `numerics.<same name>`.
- `donors`: `pooled`, `label`, `stamp`, `informative`, `EFFECT`, `RULE` → `numerics.pooling`;
  the rest → `measure.donors`.
- `forecast`:
  - `Margin`, `Logit`, `Refusal`, `run_session_id` → `predict.consumers`;
  - `RowModel`, `EmulatedRowModel`, `producers`, the float32 premises, `NOT_INFORMATIVE`,
    `NO_IDENTITY` → `predict.rowmodel`;
  - `verify`, `stage_checks`, `containment`, `stage_parting`, `PER_STAGE` → `predict.verify`;
  - the ledger (`seal`, `ledger`, `view`, `Forecast`, `load_chain`, ...) → `predict.forecast`.
- `propagate`:
  - `Edit`, `Plan`, `plan`, `cell_plan`, `affected`, `state_digest`, `OPS`, `CELL_OPS` →
    `predict.plan`;
  - `whatif`, `whatif_many`, `WhatIf`, `stage`, `guard`, `load_operands` → `predict.whatif`;
  - the prediction chain → `predict.propagate`.
- `explain`:
  - `RowCapture`, `capture_row`, `captures_from_run` → `predict.capture`;
  - the rounding bounds of the margin identity → `predict.rounding`;
  - the rest (`explain_margin`, `explain_port`, `consumer_gradient`, ...) → `predict.explain`.
- `supplied` → `predict.supplied`.
- `reads`: `readout`, `Readout`, `head_mix`, `HeadMix`, `head_mask`, `edited_block`, `claim`,
  `first_row` → `measure.readout`; the rest (`reads`, `Reads`, `Source`, `parse_source`, ...)
  → `measure.reads`.
- `compare`, `branches`, `sweep`, `pools`, `paths`, `changes`, `novelty`, `bridge` →
  `measure.<same name>`.
- `circuits` → `circuits.build`; `circuit_test` → `circuits.test`.
- `symbols`:
  - `Binding`, `declare`, `declared`, `Candidates` → `symbols.binding`;
  - `CellTarget`, `cell_value`, `cell_readout`, `hop_edge`, `gate_switch_forecast` →
    `symbols.hop`;
  - the rest (`table`, `Table`, `content`, `readout_basis`, `token_meta`, ...) → `symbols.table`.
- `candidates`, `liveness`, `components`, `subspace`, `circuit_map`, `rows`, `probe`, `sealed`,
  `frame`, `symbol_finite`, `symbol_runs` → `symbols.<same name>`.
- `sae`:
  - `logit_lens` → `measure.readout`;
  - `FIRST_ROW_CAVEAT` → `symbols.components`;
  - `open_set`, `SaeSet`, `FeatureBasis`, `TranscoderBasis`, `TranscoderSet`,
    `open_transcoders`, `saelens_ref`, `saelens_from_local`, `Decomposition`, `SaeError` →
    `features.basis`;
  - the rest (`margin_split`, `edit_vector`, `circuit`, `trace_feature`, ...) → `features.sae`.
- `features` (`FeatureCondition`, `FeatureContext`, `activations`, ...) → `features.watch`.

Private helpers moved with the code that calls them. The guards `_readout_refusal`,
`_rope_refusal` and `_LOGIT_MODIFIERS` moved from `explain` to `predict.rowmodel`. A test that
monkeypatches a private global must patch the module that now holds the call site: for example
`predict.rowmodel._CHUNK` and `predict.rowmodel.accumulation`, `predict.whatif._measure` and
`predict.whatif._complete_restore`, and `measure.readout.accumulation`.

`numerics.labels.num` now always delegates to `mdb.core.records.num`; the fallback copy kept
for an old core is gone.

### Breaking: research split to saturn-lab

Recorded after `682dd16`.

### Changed (breaking)

- The `mdb-lanes` plug-in (`packages/mdb-lanes`, import `mdb_lanes`) and the internal
  `packages/mdb-experiments` tree moved to the saturn-lab research repository. The
  engine is unchanged: `mdb lanes VERB` and the lane exports (`mdb.BenchSession`, `mdb.Project`,
  `mdb.StateGraph`, `mdb.ModelRunner`, ...) still resolve through the `mdb.lanes` /
  `mdb.lanes.exports` entry points once the plug-in is installed from saturn-lab
  (`pip install 'mdb-lanes @ git+<saturn-lab URL>#subdirectory=packages/mdb-lanes'`). Without it they
  fail as before, and the message now names saturn-lab.
- `examples/01-07`: the maintainers' scheduler wrappers (`run.sh`, `run_on_gpuhost.sh`) and
  validation logs (`validation-job-<id>.log`) moved to saturn-lab
  (`results/mdb-examples-validation/`). The scripts' and notebooks' default model paths are now
  `models/...` instead of the maintainers' mount point; set `MDB_MODEL` and friends as before.
  A rerun computes the same numbers; its custody records carry a different script sha256.

### Added

- `mdb.engine.attention_port` (`AttentionPort`, `QwenBackend`, `FluxBackend`, `cut`, `sham`,
  `paired`, `floor_arms`, `observe`, `full_probs`, `kv_group`, `kv_groups`, `class_flow`,
  `invisible_below`) and `mdb.engine.attention_observer.AttentionObserver`: per-head observation
  and cuts of attention reads for Qwen and FLUX.2 Klein, promoted unchanged from
  `mdb_lanes.attention_port` / `mdb_lanes.attention_observer` (which saturn-lab now aliases to
  these modules), with their tests.

### Removed

- `tests/test_records_v3.py::test_the_repository_v2_corpus_reads` (it read the moved
  `mdb-experiments` corpus and always skipped without it): saturn-lab
  `tests/test_records_v2_corpus.py`.

### Other changes

- `mdb.sinks` entry-point group: an installed package receives every sealed record (a factory
  returning an object with `write(record)` and optional `close()`), called once per record in
  `custody.emit` after the file sinks, each with its own deep copy. Off by default:
  `records.plugins` / `MDB_RECORDS_PLUGINS` (names or `all`; not from a project file) turns it
  on. A sink that fails to load or raises is warned about once and sealing goes on. Nothing is
  looked up while the setting is empty. See `docs/RECORDS.md`.
- Checkpoint JSON Schemas (draft 2020-12): `mdb.core.checkpoint_schema.json_schema` for the state
  document (`mdb-checkpoint-v2`) and the `checkpoint-state` record body, built in code like the
  symbol-table ones and torch-free. `docs/CHECKPOINT-SCHEMA.md` lists every field, part
  addressing and the hydrate path. `engine.checkpoint.SCHEMA`/`FILE_SCHEMA`/`KIND` now come
  from that module; the format and every record id are unchanged.
- `donors.whatif` accepts KV-cache cell addresses (`whatif_cells`, `cell_sites`): the cells
  are swapped for each donor's values through `sweep.cell_sweep`, with a per-donor verdict.
- `analysis.why_frames`: frame logic for a held-effect backtrace (residual units, chain and
  influence-set frames, data/address channel typing, remainders, renderer). No model engine
  is included.
- Neuronpedia links resolve offline from explicit overrides, layer-bound SAE metadata, or
  exact entries in the installed SAELens registry (`saelens` extra). Automatically resolved
  links retain their metadata origin; registry resolutions include the file sha256. No ids
  are guessed and nothing is downloaded. Existing explicit-mapping link records are unchanged.
- Live/recorded symbol tables display feature → carrier → consumer graphs, with Neuronpedia
  links, fixed-readout shares, error components and rounding terms. Graph-node and JSON
  inspectors render recorded Neuronpedia metadata as external feature links.
- Example 08 demonstrates the browser links with a model-free, explicitly illustrative
  preview and a local-model capture workflow. See `examples/08-neuronpedia-links/README.md`.

Config files. With no config file, nothing changes: `examples/00-hello-tiny` prints the same
record id (`d0c1d6c733c4bfa1` with torch 2.13 and transformers 5.13.1), and so does a config
file that holds only locations (serve, history, sink, project directory, storage). When a
loaded file sets a key that reaches a record (model roots, aliases, dtype, device, session,
kernel path, SAE sources, REPL init or defaults), every record carries custody that names the
file, its sha256 and those keys, so its id differs from the same record sealed without the file
(hello-tiny with only `[model] dtype = "bf16"` in a file gets a different id, which depends on
the file's path and bytes). An init file that runs is hashed into custody too. That is
intended: the record says what ran. A project file is trusted less than the user file: see
"Trust model" in docs/CONFIG.md. Details: [docs/CONFIG.md](docs/CONFIG.md).

### Added

- `mdb.machines`: machines beside the decoder engine (a `Program` protocol: sites, typed read and
  write sets, clock domains). `mdb.machines.x86` debugs an x86-64 binary executed by torchx86 in
  batched lanes: `x86.attach(program_dir, input, donors=, device=, cap=)` returns a `BinRun`
  with an x86 address grammar (`i<t>.rax`, `<pc>#<k>.mem[...]`, `init.`) and the verbs `step`,
  `next`, `finish`, `reverse_step`, `seek`, `cont`, `reverse_cont`, breakpoints and watches,
  `print`, `x`, `reads`, `set`, `fork`, `compare`, `hold`, `checkpoint`, `restart`, `forecast` /
  `verify`, `whatif` (verdicts `effect`, `no effect`, `path-diverged`, `fault`,
  `nonterminating`, with total and frozen-selection effects), `sweep` (a patch grid on lanes) and
  `symbols` (symbol-table recovery by intervention over donors; `method_v2` is a post-hoc
  variant). `BinRun.cone()` gives the answer's backward dependence cone and
  `BinRun.interchange(addr, donors)` patches a whole block from many donors, batched over base
  runs and pooled by `mdb.analysis.donors`. `mdb.machines.x86.mlp` reads torchx86's ALU dispatch
  as gated-MLP sites (`i<t>.mlp.up|gate|f|down`) with blind attribution. New record kinds
  `machine-forecast`, `machine-verify`, `machine-whatif`, `machine-whatif-result`; recovered
  tables and maps are `symbol-table` (`mdb-symbol-table-v1`, machine bindings) and `circuit-map`
  records ([docs/RECORDS.md](docs/RECORDS.md), [docs/SYMBOL-TABLE-SCHEMA.md](docs/SYMBOL-TABLE-SCHEMA.md)).
  torchx86 and `isa_bench` are optional dependencies imported normally (install isa-bench and
  capstone, put `<isa-bench>/models/torchx86/src` on `PYTHONPATH`); without them `torchx86()`
  raises an ImportError saying so, and the x86 tests skip. `machines` is an import-contract layer.
- Donor counts (`mdb.analysis.donors`): every verdict carries `donors {n, informative}` and a
  `label` (`no effect (1 donor)`, `no effect (1 donor, not informative: ...)`, `no effect (16
  donors, 12 informative)`); informative means the patched value differs bitwise from the base's.
  Multi-donor mode: `donors.whatif(run, ADDR, values, consumer)`, `donors.compare`,
  `Pool.donors(item, n, seed=)`, `donors=[runs]` on `liveness` (resample instead of zero) and
  `reads` (the donor's `p` instead of 0), and in the REPL `sweep PORT = A,B,C` (one sweep per
  origin; per cell `n_effect` / `n_informative` and the single-origin nulls another origin
  overturns).
- `mdb.analysis.paths` and `whatif ... path=true`: after a port edit, the downstream attention
  argmax moves (`path-diverged`: first, count, heads, ties) and the paired total against
  frozen-selection effect (`hold t*.L>=k.p` at the unedited reference).
- `mdb.analysis.units` and `explain M[a,b] units=K`: the K MLP units of largest contribution and
  the K selected but zero-valued units (gate on, contribution ~0), which a contribution ranking
  never lists.
- `mdb.analysis.bridge` (library only): a batched functional forward over a small Llama-family
  model (`Fwd`, with `edit`/`hold`/`capture`) and `transplant`, `paired` + `channel`, `pairs`,
  `class_swap`, `bridge_verdict` and `attach_mask`. `mdb.analysis.novelty` (library only):
  `bridge_share`, `novelty` (`novel` / `input re-encoding` / `no bridge code` / `undecidable`),
  `permutation_null`, `answer_separable`, `walk_back`.

- Checkpoint stores (#517, `mdb.core.checkpoint_store`): a project checkpoint is also
  published to an S3-compatible bucket (`s3://bucket/prefix`, MinIO; boto3 via the new `s3`
  extra) or a directory, and `Debugger.run_from(record id)` in any other process fetches it
  (record and blobs, each checked against its sha256) into the project, or into a local cache
  project when none is attached, then rehydrates it as before. Blobs a store holds are not
  sent again. A published record names the store's URI (`body.store.uri`, no credentials); a
  record written without a store is unchanged. `run.dump("s3://...")` and
  `Run.checkpoint(durable="s3://...")` publish through the cache project. Config: `[storage]
  checkpoint_store`, `endpoint`, `checkpoint_cache` (`MDB_STORAGE_CHECKPOINT_STORE`,
  `MDB_STORAGE_ENDPOINT`, `MDB_STORAGE_CHECKPOINT_CACHE`); credentials from the environment
  only. Python: `store=` on `checkpoint.save`, `checkpoint.load`, `Debugger.run_from` and
  `Debugger.load_checkpoint`; `checkpoint.fetch`.
- Checkpoints as content-addressed tensor pointers (#517, `mdb.engine.checkpoint`). A
  checkpoint holds the native state at a cut (per-layer K/V as parts, the hidden carrier of a
  row in flight, logits, cut metadata and parent fingerprint), the cursor's port and staged
  edits, the committed edits and their tensors, the recipe and the lineage. It is stored in a
  file or in the project store (one tensor blob per part, deduplicated by sha256) with a sealed
  `checkpoint-state` record, and rehydrated with no prefix recompute, bit-identical at any
  cursor (a cut inside a row included). `Debugger.run_from` takes a path, a record id or prefix,
  or a loaded checkpoint, with `replica=` and `verify=` (replay the recipe once, measured).
  `Run.checkpoint(durable=PATH_OR_PROJECT)`, `Run.fresh()` and `Debugger.load_checkpoint` are
  new. `Debugger.checkpoint` also stores the state, and `Debugger.restart` rehydrates it
  (`replay=True` replays; `verify=True`). `run.dump(..., at=, history="cursor|row|root")`
  is new. Measured on CPU with Qwen3-0.6B: a cut after 80 stepped rows rehydrates in 0.08 s
  against 10 s of recompute; after a 511-row batched prefill, 0.38 s against 0.97 s.
- Runs rehydrated from a checkpoint keep the source's fingerprints and lineage
  (`run.lineage`). Checkpoints move between the source run and a reloaded one in both
  directions, and across an earlier checkpoint of the same lineage. `restore` refuses a
  checkpoint before the run's first mark, or one off its lineage, by name.
- `Branches` builds its reference with `Run.fresh()` (the checkpoint, not the tokens). `Pool`
  items and `each` items take `core` (alias `from`), and `Debugger.each(..., core=)` sets it for
  the items with no prompt, tokens or core of their own (never for a pair donor).
- A checkpoint's seal gives integrity, not authenticity (a stripped-and-resealed edit history
  loads), so a run rehydrated from one is labelled `from checkpoint <id>, path unverified`
  (`run.from_checkpoint`) until `run.verify()` replays its path: in every read's provenance (the
  REPL shows `[measured, from checkpoint ab12cd34…, path unverified]`), in
  `procedure.from_checkpoint` and in `custody.from_checkpoint` of every record sealed about it,
  REPL or Python API (`seal_record(run=...)`: Branches, Pool, each, forecast, whatif, trace,
  sweep, circuits, symbols, checkpoints). `fresh()` inherits it. `verify=True` (`run_from`, `restart`, `Checkpoint.run`)
  raises `CheckpointUnverified` on failure, also when it cannot check (a lineage rooted at
  another checkpoint needs `root=`); `verify="report"` records the result instead.
- Active holds are re-armed on load: the checkpoint keeps each hold with the source values it
  reads from the cut's row on, and the reloaded run continues held, bit for bit
  (`holds="drop"` records them as dropped instead).
- REPL `start from=ID|PATH [verify=true|report]` starts from a checkpoint.
- `mdb serve` reads the cuts of `checkpoint-state` records (`serve/states.py`): a session
  checkpointed with `Debugger.checkpoint` has addressable cuts in the recorded frame and
  timeline, its slot tensors read from the verified parts; projects with old native cuts and
  new checkpoint states show both.
- saturn-pub 0.4.3 (mdb now requires `saturn-pub>=0.4.3`): `saturn_pub.core.cut_blocks(cut)`,
  `Blocks` and `StateCut.from_blocks` are the public block form of shared state tensors;
  checkpoints use them instead of saturn-pub internals.

- TOML configuration: `~/.config/mdb/config.toml` (respects `XDG_CONFIG_HOME`), a project's
  `mdb.toml` or `pyproject.toml` `[tool.mdb]`, and a file named by `MDB_CONFIG`. Precedence:
  command line, environment, `MDB_CONFIG` file, project file, user file, defaults. Sections:
  `[model]` (roots, aliases, dtype, device), `[project]` (dir, session), `[records]` (sink,
  append, payloads), `[custody]` (kernel_path), `[serve]` (host, port, allow_hosts), `[repl]`
  (init, history, defaults), `[storage]` (shared_tensor_store), `[sae]` (named sources).
  Unknown keys and wrong types are errors that name `file:key`.
- Settings that change a verdict (floors, `recheck`, branch `mode`/`batch`, `lookahead`,
  `prefill`, `retain_rows`, `prereg`, `script`, `seed`) and `allow_remote` are refused by name
  in a config file, with the reason and the per-call way to pass them.
- `mdb config show | explain KEY | init [--project DIR] | check`. `explain` lists every source
  that sets a key, highest first, and marks the one that wins.
- Custody records a `config` block when a loaded file sets a recorded key: each such file's path,
  sha256 and recorded keys, and the resolved value and origin of each.
- Python entry points read the config for arguments left as None, with the same precedence:
  `load_local` (dtype, device; a name or alias as `path`), `tiny_model` (dtype), `open_tiny`,
  `attach` (project dir and session; `project=False` for none), `custody.declare`
  (kernel_path), `custody.records_to` and `Debugger.records_to` (sink, append, payloads).
- saturn-pub 0.4.2 (superseded by the 0.4.3 requirement above): `shared_store.set_shared_store(root)`
  names the shared tensor pool explicitly (before `MDB_SHARED_TENSOR_STORE` and
  `.mdb-storage.json`); `shared_store_root()` reads it.
  mdb passes `[storage] shared_tensor_store` through it and does not change the environment.
- Trust model for project files (they may come from a cloned repository): a project file may
  not set `repl.history`, `serve.allow_hosts` or `repl.trusted_projects`; its `project.dir`,
  `records.sink`, `storage.shared_tensor_store` and `repl.init` must resolve inside its
  directory (`storage.checkpoint_store`, `endpoint` and `checkpoint_cache` are not checked and
  may point anywhere); its init file runs only from a directory listed in the user file's
  `[repl] trusted_projects` (or when passed with `--init`). Discovery skips files the user does
  not own, and outside a repository and the home directory looks only in the working
  directory. An unparseable `pyproject.toml` without `[tool.mdb]` is skipped.
- Init files are hashed into custody (`init: [{path, sha256}]`) and may not pass `lookahead=`,
  `prefill=`, `retain_rows=` or other verdict arguments (nested `source` included).
- An alias may not be named `tiny:...`, `http://...` or `https://...`; `mdb engine` and
  `mdb serve` print `alias NAME -> TARGET (source)` when one is used.
- `mdb engine --session NAME`, `--records PATH`, `--[no-]records-append`, `--[no-]payloads`,
  `--kernel-path NAME`, `--prereg FILE`, `--init FILE`, `--no-init`; `mdb serve --session`.
  `mdb serve --project` is optional when `[project] dir` is set.
- `start` and `run` take `lookahead=none|layer|auto` and `retain_rows=N` (previously only
  reachable from Python).
- `[model] roots` / `MDB_MODEL_ROOTS`: model directories searched by name with the Hugging Face
  cache. `[model] aliases`: short names for a directory, a model name or `tiny:FAMILY`.
- `sae load NAME` with no path loads a `[sae] sources` entry.
- REPL init file (`[repl] init`, run before the start line and `--script`), interactive history
  file (`[repl] history`; never written over a file that is not readline history), and display
  defaults (`[repl] defaults`: `print.top`, `print.slice`, `x.count`, `info.limit`,
  `checkpoints.limit`, `sweep.max_calls`; budgets and `symbols limit` change results and are not
  configurable). `Arg(configurable=True)` marks the arguments that may be set this way.
- Environment names follow `MDB_<SECTION>_<KEY>`: `MDB_MODEL_DTYPE`, `MDB_MODEL_DEVICE`,
  `MDB_MODEL_ROOTS`, `MDB_PROJECT_DIR`, `MDB_PROJECT_SESSION`, `MDB_RECORDS_SINK`,
  `MDB_RECORDS_APPEND`, `MDB_RECORDS_PAYLOADS`, `MDB_CUSTODY_KERNEL_PATH`, `MDB_SERVE_HOST`,
  `MDB_SERVE_PORT`, `MDB_SERVE_ALLOW_HOSTS`, `MDB_REPL_INIT`, `MDB_REPL_TRUSTED_PROJECTS`,
  `MDB_REPL_HISTORY`, `MDB_STORAGE_SHARED_TENSOR_STORE`.
  The older `MDB_RECORDS`, `MDB_KERNEL_PATH`, `MDB_SHARED_TENSOR_STORE` and
  `LLM_MODELS_EXTRA_ROOT` still work. Setting an old and a new name to different values is an
  error.
- Runtime dependency `tomli` on Python 3.10 (3.11 and later use `tomllib`).
- Key-cell credit (`mdb.analysis.symbol_finite`): `edit_bindings(run, bindings, row, dose=,
  donor=)` makes a fresh run with a binding's k/v cells moved to `x + dose (target - x)`
  (target zero or a donor run's cell); `credit(run, edited, reader, binding)` splits every
  attention output's change at the reader row into routing (`dp v0`), payload (`p0 dv`) and
  interaction (P07 `transport_finite_split`, derived-exact) plus the measured native remainder,
  each also on the binding's own sources, so a binding of `k` cells only now gets a read.
  `symbols.table(finite="zero"|donor)` adds a `finite` cell per listed binding.
- Indirect share explained: `symbol_finite.indirect` closes the native consumer change as direct
  reads + rest of attention + per MLP layer gate / up / interaction (P15 `swiglu_finite_split`
  through `W_down^T c`) + remainders + final-norm term + rounding, splitting
  `hop.indirect_share` by layer and part; `adjoints` adds a derived-local column weighted by the
  consumer adjoint through the remaining layers (`explain.consumer_gradient`).
- Dose policies (`mdb.analysis.symbol_runs`): `DosePolicy` (abstract) with `EnvelopeDoses`
  (default), `GridDoses` and `BisectDoses`; `decision_envelope` (exact rational upper hull of
  readout lines, ported from cmachine `tools/decision_envelope.py`); `dose_sweep`; and
  `liveness(doses=)` / `symbols.table(doses=)` add `causal.doses`. The envelope default runs no
  dose beyond the null and full arms unless a token is predicted to win strictly between them.
- Pairwise binding interactions: `symbol_finite.interactions(run, bindings, reader, order=2)`
  (2..12 bindings): native joint edits of every subset up to `order` and their Moebius terms
  (P29 `mobius`, checked by `mobius_inverse`); `symbols.table(interactions=[...])`.
- Per-token lifetime: `symbol_runs.lifetime_ledger(run, rows="all")` gives one mass scalar per
  binding and reader row across a generation from the native `p` only (column claims);
  `symbols.table(ledger=)` adds it as `report.ledger`.
- Symbol identity across runs: `symbol_runs.interface_row`, `interface_compare` and `witnesses`
  (cmachine `cm_interface_compare`): equal scope and arguments with a different result is a
  witness against two bindings being one symbol.

### Changed

- Requires `saturn-pub>=0.4.4`: `explain.consumer_gradient` (and mdb-lanes' native circuit lane)
  call the public `DecoderAdapter.native_cache`, `run_layer` and `apply_logit_softcap` instead of
  the adapter's private methods.
- `Branches.run(mode="batched")` arm records: native-module port edits are under `edits` and cell
  edits under `cells`, in the stepped path's shape (`port`, `op`, `selection`, `layer`/`row` or
  `cell`, `origin`); they used to be all under `cells`. Per-arm `seconds` is the sweep's wall
  time divided by the arms, not 0.0. Sealed branches records with batched arms get new ids.
- A rechecked batched arm's top-level `M`, `dM`, `argmax`, floor, `above_floor`, `stability` and
  `kernel_path` are the stepped measurement's; the batched ones are kept under `batched`.
  `table()` rows and `compare()` carry `rechecked`. They used to stay the batched numbers, with
  the stepped ones only under `stepped`. The stepped floor has no null-vs-stepped term, so
  `kernel_delta` is bounded by `batched.floor`, not the top-level floor. Record ids of rechecked
  arms change.
- `Debugger.checkpoint` no longer stores a whole native cut beside the checkpoint state (K/V was
  stored twice: measured 194 KB against 105 KB for a 199-row tiny run). Cuts in projects written
  before are still read; a value taken from a checkpoint by name rehydrates its state.
- A string that names both a file and a project record is refused as ambiguous by
  `run_from`/`load_checkpoint`; a checkpoint whose kept cuts do not chain parent to previous
  mark is refused.
- `run.dump(path)` saves at the cursor by default (before: at the run's first stepped row) and
  writes a `mdb-checkpoint-file-v2` file sealed by a `checkpoint-state` record (before: an
  `mdb-core-file-v1` file and a `core-file` record). `core_file.load` reads both; the old
  writer is `core_file.dump_v1`.
- Saving at an earlier boundary than the cursor is refused when the run edited after it,
  committed or staged. Before, the default capture was dropped, `post_split_edits` counted
  them, and the file silently held the state without those edits.
- Loading a checkpoint or core file on another dtype, device or weights is refused unless
  `replica=True` (before: an automatic replica).
- `Debugger.checkpoint` adds a `checkpoint-state` record next to the `checkpoint` record, so a
  project lists both. Its `checkpoint` record and recipe are unchanged.
- Record ids: verdicts now carry `donors` and `label`, so a record whose body stores donor
  fields has a new id for the same inputs: `sweep` (its table gains `informative`, its cost the
  extra probes) and `prompt-set` (`each` summaries list more fields per item). A `whatif`
  record is the prediction sealed before the native run and holds no verdict.
  `examples/00-hello-tiny` (a forecast) prints the same `d0c1d6c733c4bfa1`.
- Output: a null verdict prints its donors (`no effect (1 donor)`); `sweep` prints a `nulls:`
  line and reads the base value at every cell, so it runs more probes (the `prompt_rows` golden:
  11 -> 34); `each` summaries list more fields per item.
- `--device` applies to tiny models (`mdb engine tiny:qwen2 --device cuda`, `mdb serve --tiny`,
  `open_tiny(device=)`, the selfcheck). It used to be accepted and ignored: tiny models always
  ran on the CPU.
- `mdb serve --model` takes the same forms as `mdb engine MODEL`: a directory, a cached model
  name, a configured root or alias, or `tiny:FAMILY`. It used to accept a directory only.
- `mdb engine --connect URL` refuses `--dtype`, `--device`, `--project`, `--session`,
  `--records`, `--kernel-path` and `--prereg`: they belong to the server. `--dtype` and
  `--device` used to be accepted and ignored.
- Selfcheck: `--tokens N` is now `--generate N` and `--json PATH` is now `--out PATH`. The old
  flags still work and print a notice on stderr.
- mdb-lanes (`packages/mdb-lanes`): `mdb lanes public --local` defaults to mdb's `[model] dtype`
  (bf16), the same as `mdb engine` and `mdb serve`. It used to default to fp32, so the same checkpoint opened in a different
  numeric scope and session. `--tiny` lanes decoders stay CPU fp32, which is the only dtype
  they build.
- The Python defaults of `load_local`, `tiny_model`, `open_tiny`, `attach`, `records_to` and
  `custody.declare` are now None, meaning the configured value; with no config the result is the
  same as before (bf16, cpu, no project, `./records-<run>.jsonl`, `undeclared`).
- `sae load`: `cache` and `verify` have no registry default (they still default to 4 and false
  when loading), so that a configured source's values apply unless given on the command line.

### Fixed

- `--device cuda` without CUDA, or a bad device string, is a one-line error (`check_device`),
  not a traceback.
- A refused record sink stays an error after `custody.declare()` or `custody.clear()`; it used
  to be cleared, and records then sealed with no sink file and no error.
- `compare A B consumer=C` was refused (only `--consumer C` parsed), though its usage, the
  README and the other consumer verbs say `consumer=C`. Both forms work.
- `DynamicCache` is truncated by a negative count (`rows.crop_to`), which both the pinned and
  the newest transformers accept; newer releases refuse the absolute length that
  `probe.suffix_sweep`, `probe.span_mask` and `liveness` passed to `crop`.
- `mdb records migrate --help` and `mdb records verify --help` print their usage instead of
  treating `--help` as a path; `mdb engine --help` names the program `mdb engine` (not `python
  -m mdb.repl`); `mdb serve --help` describes live mode and the loopback-only binding; the
  top-level help shows `mdb serve --project` as optional.

- `FeatureContext.acts` could serve activations from an earlier cut or other staged edits: its
  memo was keyed on the stop name and edit counts. It is keyed on the new `Run.stage_key` (cut
  fingerprint, stop, and the staged edit and cell objects).
- `component_binding` and `transcoder_binding` refuse a `features=` list that repeats an id; a
  repeat used to be counted twice and break closure silently.
- `Branches.add_null(kind="answer")` refuses a consumer whose readout vector has zero norm
  (`Margin(a, a)`) instead of writing NaNs.
- `circuit test`'s layer-call counters are marked as mdb's own hooks, so they no longer make the
  adapter copy the K/V cache on every transition (tiny Qwen2, 3 tests: 48 cache updates and
  4128 bytes copied before, 12 and 384 after; margins unchanged). On an RTX 4080 in bf16 a
  circuit test is 5.7% and 5.1% faster on Qwen2.5-0.5B (32 and 256 tokens) and 5.3% and 2.7% on
  Qwen3-0.6B-Base, 36 to 50 ms a test, with the same peak memory and identical margins
  (`packages/mdb-experiments/results/circuit-test-hooks-20261128`).

### Deprecated

- `.mdb-storage.json` for the shared tensor store: use `[storage] shared_tensor_store`. The file
  is still read when neither the environment nor a config file sets a store. `mdb config check`
  reports it.

## [0.2.3] — 2026-11-16 (release/mdb-0.2)

Fixed: with `MDB_RECORDS` set, declaring custody before the first sealed record stopped the sink
file from opening, so records were sealed but never written to it.

## [0.2.2] — 2026-11-16

Record schema `mdb-record-v3`. Every record sealed from this version on has a new id, even with
the same content, so anything that compares or cites ids must migrate them (`mdb records migrate`). Record content is unchanged: `examples/00-hello-tiny` prints the same
output except the forecast's record id (`f30d4d21ce1341f0` -> `d0c1d6c733c4bfa1` with torch 2.13
and transformers 5.13.1), and the v2 records of that run migrate to exactly the ids the v3 run
seals. Format, bounds and migration: [docs/RECORDS.md](docs/RECORDS.md).

### Changed (breaking)

- `seal_record` writes `mdb-record-v3`. The record you get (`seal_record`, `sink.records()`,
  `index.get_record`) has the same fields as before. Its stored form, which the id is the sha256
  of, keeps the execution profile as `execution_sha256` (the profile is stored once per project
  session and once per sink file) and a column's values as base64 bytes. A plain `json.loads` of
  a sink line or index row is the stored form; use `records.load_record(line, execution=...)` or
  `sink.records()` for the record.
- A record sink writes one `{"mdb_execution": "mdb-execution-v1", ...}` line per execution
  profile, before the first record that uses it. Code that counts sink lines should count
  records (`sink.records()`), not lines.
- Bounds: a v3 record's stored form may be 1 MiB (was 64 KiB) and hold 65,536 JSON values
  outside columns (was 4,096). The 64-item list bound and 4 KiB text bound are unchanged.
  Consequence: results that were compacted at 64 KiB now fit inline. A `Branches.seal` record
  of 25 arms x 6 probes x 40 values is no longer compact (its arm rows are in the record, not
  behind `arms_payload`). An `each` summary of 64 `whatif` items is 61,428 bytes (v2: 62,168,
  95% of the old cap; measured).

### Added

- Column claims: `records.nums(values, authority, proof=, unit=, shape=, dtype=, store=)`, many
  numbers under one label with a shape and a dtype (`float64`, `float32`, `int64`), and
  `records.nums_values(claim, store=)` to read one back as an array. Up to 65,536 values inline
  (about 8 bytes per float64 value stored, against about 70 for a `num`); more go to a tensor
  blob in the project store by sha256-checked pointer. No producer emits columns yet: existing
  record bodies are unchanged.
- `records.load_record`, `records.migrate_record`, `records.same_content`,
  `records.stored_record`, `Sink.executions()`.
- `mdb records migrate PATH [--out DIR] [--force]` and `mdb records verify PATH`
  (`mdb.core.migrate`): writes `NAME.v3.jsonl` and `NAME.v3.map.json` (v2 id -> v3 id, source
  and target sha256) for a record file or every record file under a directory; never in place.
  Every migrated record is read back from the new file and compared field by field with its
  source before the file is kept. Ids cited inside bodies keep their v2 value (the map resolves
  them). Measured on the repository's 607 stored v2 records (11 files: branches, pool,
  core-file): all migrated and read back equal in 3.4 s; stored size 8.39 MB -> 7.59 MB.
- `docs/RECORDS.md`; `docs/PERFORMANCE.md` (what is fast since 0.2.1, `lookahead`, foreign hooks,
  known remaining costs).
- `probe.span_mask(run, spans, suffix, letters=, X=)`: answer-step span masking over a stored
  sequence (`mask`, `zero`, `mask_last` at every layer and head, all arms batched against one
  prefix cache), with a null arm and a cache-free check; `probe.suffix_sweep` needs a `hint` binding only
  when the `M2` or `M3` arm is requested (the default arms include both).
- saturn-pub (same version, 0.4.1): `residency="streamed"` takes two transport options, off by
  default: `prefetch=True` (needs `pin_host=True`; copies the predicted next block on a side
  CUDA stream; modules under 4 MiB are copied inline) and `host_embedding=True` (embedding rows
  gathered in host memory). The residency contract records them only when on, so existing
  receipts are unchanged.
- mdb-lanes: Qwen bench sessions take `publication="per_call"` (default: one durable publish per
  `step`/`generate` call) or `"per_token"`, also as `mdb lanes bench open|resume --publication`.

### Kept

- v2 records (`mdb-record-v2`) are read and verified as before everywhere: sinks (v2 and v3 lines
  may share a file), project indexes, core files, `mdb serve`. Their 64 KiB bound and their ids
  are unchanged. Legacy `mdb-circuit-investigation-v1` records are read as before.
- Custody, seals and fingerprints: custody blocks, payload lines, trail fingerprints and receipts
  are unchanged; only record ids and the stored encoding changed.

### Measured (laptop CPU, tiny random Qwen2, one run each)

| | v2 (0.2.1) | v3 |
|---|---|---|
| `each` over 32 prompts (`whatif`), 32 item records + summary, plus a 28-row `row_table` trace record: stored bytes | 205,458 | 180,299 (-12%) |
| same, sink file bytes | 205,492 | 182,210 |
| one `whatif` record (mean of 32) | 5,198 | 4,458 |
| `trace` record (row table, 28 rows; payload 17,724 bytes, unchanged) | 2,291 | 1,552 |
| `prompt-set` summary (32 items) | 36,834 | 36,094 |
| seal all 34 / verify all 34 (ms, median of 20) | 16.5 / 11.9 | 12.9 / 12.7 |
| sink write 34 / read and verify 34 (ms) | 2.7 / 12.8 | 3.3 / 13.9 |
| a 28 x 32 grid as `num`s: bytes, seal, verify | 65,180 B, 8.9 ms, 6.7 ms | 65,218 B, 7.0 ms, 7.0 ms |
| the same grid as one column (`nums`) | not available | 10,040 B, 0.39 ms, 0.38 ms |
| read and verify the repository's 607 stored records (11 files; v2 originals vs their v3 migrations), median of 5 | 0.617 s | 0.668 s |

### Fixed

- `explain`'s first-order column and `mdb-lanes` `circuit_native.consumer_gradient` called
  `DecoderAdapter._cache` without the `layer_index` argument 0.2.1 added, and raised `TypeError`
  (22 test failures in `test_analysis_explain.py` / `test_analysis_casts.py` on 0.2.1).

## [0.2.1] — 2026-11-15

Stepping speedups from the 2026-11-14 architecture review. Most of the change is in `saturn_pub` at the repo root, which mdb steps through. Trail fingerprints, receipts, record ids, tokens and logits are bit-identical to 0.2.0 on tiny Qwen2/Qwen3 CPU in bf16 and fp32 and in `00-hello-tiny`; trail fingerprints, tokens and logits are identical on Qwen2.5-1.5B on the GPU host, and example 04's records match field for field except the fields that differ between any two runs (custody time, payload path, per-arm seconds); evidence and numbers in `packages/mdb-experiments/results/step-speedups-20261115/`. Measured: a stepped row at T=1024 went from 802 to 98 ms on the laptop CPU (the review's probe config) and from 644 to 109 ms on Qwen2.5-1.5B on an RTX 4080; example 04's smoke items ran 2.7x faster.

### Changed (faster, same output)

- A layer transition no longer re-hashes the K/V layers it did not write: `saturn_pub.values.describe_remembered` reuses a tensor's descriptor while the tensor object, version counter, data pointer, shape, stride, dtype and device are unchanged (the same guard the `shares_state` contract uses). `describe` and `StateCut.verify` never use it and always re-hash.
- The finite check of the decoder state skips tensors it already found finite and that are unwritten since (same key).
- The native `DynamicCache` holds the state's K/V tensors by reference (a plain `DynamicLayer` concatenates, never writes) only while no foreign forward or forward-pre hook is registered on the decoder layer's modules or globally (`torch.nn.modules.module`), checked once per transition; mdb's own port and trace hooks (`saturn_pub.core.own_hook`) do not count. With a foreign hook, and for sliding-window, offloaded or lazily appended cache layers, the cache is filled by copy as on main. Writes that bypass the version counter (`.data`, numpy, dlpack, raw kernels) stay undetected, as on main.
- A grown K/V layer's chunks are version-guarded once, when they join (`_Appended.guard`), not re-walked by every cut; `held_bytes` visits each shared tensor and block form once; `each` records its per-item `bytes` with one walk (`Run.held_total()`, same value).
- A session reuses its last seal when it seals the very same state object again with the same parent, slot descriptors, model identity and execution contract (`_record`, then `capture`, then the next `_head`); mappings with plain string keys are sorted without JSON-encoding each key (the same order: tested against the canonical sort).
- The frozen-model guard compares a flat snapshot of the module tree (dict identities, item identities, tensor versions and pointers) in C-level passes, and falls back to the exact `_tensor_guards` comparison when anything differs.
- `symbols.hop_edge` and `symbols.gate_switch_forecast` cast the float64 MLP weights one layer at a time instead of caching every layer's (the 17 GB peak on 1.5B); `cache=` now holds only `c . W_down` per layer and the spectral permutation. Same values (identical JSON on two configs).

### Added

- `lookahead="auto"` (opt-in): one full-layer probe serves every port of a layer while nothing is staged for it; with an edit or cell edit staged it stops at the cursor as `"none"`. `status()["computed_past_cursor"]` says which probe ran. The default stays `"none"`: `lookahead` and `computed_past_cursor` are fields of forecast records and recipes, so changing the default would change record ids and the forecast's sealed-before-native-code guarantee (owner decision).

### Behaviour change

- On the by-reference path (no foreign hooks), a forward hook or port controller that writes any K/V tensor of the state in place before the native layer replaces it (including a pre-hook writing the pending layer's existing rows) now gets `InPlaceWrite` (and the session is poisoned until a restore), as for any other shared state tensor. Before, the write went to a private copy. A post-hook writing the freshly concatenated pending layer is still adopted, as on main. With a foreign hook registered the copying path is used and nothing is refused, as on main. Cell edits (`set_cell`) are copy-on-write and unaffected.

## [0.2.0] — 2026-11-14

Covers `main` (8c019ee, 2026-11-13) to `mdb-pre-release` (2026-11-14): the `mdb-engine-refactor` work of 2026-11-14 plus `claude/mdb-lanes-integration-20261114`. `pyproject.toml` and `mdb.__version__` are 0.2.0.

Why a minor bump. The package is pre-1.0, so a breaking change moves the minor version. This release adds many public objects and changes three defaults or behaviours that existing scripts can hit (see Changed). A patch bump would understate both.

### Added

- **Debugger objects, `docs/BRANCHES-POOLS-HOLDS.md`:**
  - `Run.set` takes REPL selectors and cross-run `ValueRef`s (`donor.ref(addr)`) carrying their origin pointer.
  - Holds: `run.hold(addr, source=)` for attention weights, norm scales (`norm_scale`, `attn_norm_scale`, `mlp_norm_scale`) and cells; `run.release`, `holds.final_held_logits`.
  - `Branches` (`dbg.branches`): named arms from one checkpoint, one shared floor, built-in nulls (`random`, `self`, `answer`), stability band, kernel path, sealed `branches` record with custody; `probes={name: fn}` read on every stepped arm before restore; batched mode for whole-cell and native-port arms (`a q k v n g sg u f A o m`) via `sweep.PortPatch`.
  - `Pool` (`dbg.pool`): sealed value sets with leave-one-out and class means, donor rules, matched-norm random, `save`/`load` with integrity checks.
  - Core files: `run.dump(path, row=, capture=)` and `dbg.run_from(path)` with a null check on load; cross-dtype reload is a labelled replica.
  - Transcoders: `sae.open_transcoders`, `TranscoderBasis` (mwhanna layout, `to_saelens()`), `components.transcoder_binding` as an MLP-write `ComponentBinding`.
  - Custody and sinks: `dbg.custody(script=, prereg=, kernel_path=)`, `dbg.records_to(...)`; env `MDB_SCRIPT`, `MDB_PREREG`, `MDB_KERNEL_PATH`, `MDB_RECORDS`.
- **Subspaces:** `analysis.subspace.SubspaceBinding` (basis + authority `derived-exact` / `fitted` / `supplied`), `readout_subspace`, `class_mean_subspace`, `from_pyvene`, `decompose()` into a `ComponentBinding`, `interchange` on `Branches`, `iia`.
- **Symbol table:** name-keyed stats, frames and JSON schema (`to_frame`, `to_arrow`, `to_parquet`, `json_schema`), `CandidateSet`, new columns (contrast, mask_delta, share, mass_nonsink, sink_ratio, role/slot/map_digest, labels, causal), components section, `LabelSymbol` port, replay by record id; `circuit_map` (Slot/Edge/Map, bind, freeze, cell census); `symbols.gate_switch_forecast` (first-order forecasts with and without gate switches, beside `hop_edge`); `cell_readout` / `CellTarget`.
- **Features and watches:** component bindings over residual SAE bases, feature addresses `feature[f]@t<r>.L<l>.h` and `@cache` cells, `FeatureCondition` in watch/break; multi-site watches (`FeatureCondition(text, contexts)` with `features.feature_sites({layer: basis}, row=r)`).
- **More verbs:** `Run.feed` + `feed` op, trace watch replay (`TraceCondition`), `rows.row_table`, `probe.suffix_sweep`.
- **Named symbols** from a transplant result, usable as addresses (`symbol NAME = ...`).
- **Interop:** `mdb.interop` (nnsight, TransformerLens, pyvene Qwen3 shim, circuit-tracer names, `circuit_tracer_graph` adapter, SAELens names and local-path loader, `names.tl_hook`), `interop.clone.shared_clone`; `docs/INTEROP.md`.
- **Sweeps:** planned layer calls printed, cap at 50000 without `max_calls=`, snapshot rollback, sealed `sweep` record.
- **Examples 00–07**: `00-hello-tiny` runs on a laptop CPU with no download (checked by `tests/test_example_hello_tiny.py`); 01–07 are real-model experiments, each as `.py` and a generated `.ipynb`.
- **Docs:** install line and CPU hello world at the top of the README, a glossary, "Two floors" (the 1-spacing verdict floor vs the 2-spacing margin noise floor), a comparison with TransformerLens, nnsight, SAELens, pyvene and circuit-tracer, `docs/README.md`, `docs/PROOF-IDS.md`, and a rewritten `docs/INSTALL.md`.
- `CHANGELOG.md` (this file).

### Changed

- `Branches.run(mode="batched")` defaults to `recheck="band"`: only arms with `1/k <= |dM|/floor <= k` are re-measured stepped (was: the caller's choice). Every batched row carries `recheck = {done, why}`. `recheck=0`, `"all"` and an int `k` keep their old meaning.
- `records_to(path)` refuses (`FileExistsError`) an existing non-empty file that this process did not open, unless `append=True` (`MDB_RECORDS_APPEND=1`). With no path, a directory or `{run}` in the name it writes a per-process, per-mrun-job file (`records-<MRUN_JOB_ID>-<time>-pid<pid>.jsonl`). Rerunning examples 04–07 locally into the same `out/` now needs `append=True`, a fresh `MDB_OUT` or deleting `out/records.jsonl` (example 03 already deletes it).
- A layer step on a model whose attention forward was rewritten after attach (nnsight `.source`) now refuses with the reason (`ValueError`) instead of stepping. Before, reads of `qr`/`kr`/`s`/`p` raised `KeyError` and edits at those ports could go unapplied.
- `whatif`, `whatif_many` and `forecast.seal` refuse a run with active holds. Measured on a tiny model: the prediction was the free continuation's while the held native change differed. Release the holds first, or measure the held arm with `Branches`.
- Verdicts: an effect within the floor needs native and emulated to agree on the sign; the worst-case rounding interval is information, not `unresolved`; per-stage containment on native operands.
- Prefill follow-ups: code uses `run.first_row` / `run.root`; records carry `procedure {prefill, first_row, prompt_rows}`; `Run.set` stages without a probe unless `check=True`.
- Lane-era code lives in `packages/mdb-lanes` (`mdb_lanes`); `mdb lanes` dispatches to the plug-in.
- **Package split:** the maintainers' internal experiments, results, audits, lane-era docs, unapproved loose examples, maintainer tools and internal trackers (`issues.jsonl`, `investigations.jsonl`, `features.json`, `PROVENANCE.json`) moved out of `packages/mdb` to `packages/mdb-experiments` in the repository; they are not part of `mdb-runtime`. The sdist went from 145 MB to under 2 MB; the wheel never contained them.

### Fixed

- Custody: record sinks no longer collide across shards. A compact `Branches.seal` record's `arms_payload` (`state: "absent"`) and any other store-less `bounded.put_json` payload is written to open sinks as an `mdb_payload` line (`Sink.load_json`), so per-arm probe values are sealed. Records and ids are unchanged.
- nnsight `.source` after attach (above).
- Forecasts under active holds (above).
- Twelve fixes from a review of the debugger core (pools, core files, holds, branches, custody, transcoders).
- From running the examples: SAELens local-path loader; the stop reason of a watch that is also a breakpoint; `forecast.seal(staged="include")`; `ResidualCapture` offline component binding; stability (kernel-sensitive band, per-model calibration, `kernel_path` on verdicts); `names.tl_hook`; circuit-tracer adapter (pinned environment only).
- A cache-cell value of shape `(d,)` is normalised to the block shape at arm creation.
- `symbols.table`: the `subspaces` parameter was shadowed by co-readout spans; `circuit_map.freeze` keys bindings by symbol name, not page position; `hop_edge` shadowing and `row_table` diagonal; `cell_readout` is affine under a V bias (Qwen2); `interop.tl.processed` reads the bridge flag; `custody._from_env` clears a stale error after a successful re-read.
- Release-gate fixes: opening a record sink twice on one path (a re-run notebook cell) returns the open sink instead of writing every record twice; a suffix-less path that does not exist yet (`Path("out/sinks")`) is a directory, so per-run naming applies (`out/records.jsonl` stays a file; a trailing `/` or an existing directory also work); a `watch` set when its address is already computed on the cursor's row takes that value as its baseline (as gdb does) and `watch` reports where the baseline was taken; the server's reduce route accepts the pointer an op result such as `print` returns; and a client that disconnects while its op or console line runs cancels that job (the op is interrupted and rolled back, a queued job never runs) instead of holding the worker. Example 01's launcher passes `MDB_NPAIRS` through for a smoke run.

### Known issues

- `until logits` after `start prefill=K` stops at the logits of the first stepped row, not the last row; name the row (`until t5.logits`).
- A role in a prompt set binds the first token of a multi-token word; the other tokens are not part of it.
- Ports of rows prefilled in one batched call cannot be read or edited; use `start prefill=K` so those rows are stepped.
- Every automated test uses a tiny random CPU model; real models are checked by hand on the maintainers' GPU.
- Pre-existing test failures (they also fail on the previous release): `test_two_logits_are_indexed_then_cast` (`stage_checks` casts the full logits row); `test_head_selected_patch_on_a_second_device[mps]` on Apple MPS; and, in some environments, `test_golden_transcript[predict_forecast]` and `test_the_script_names_every_registered_op`.
- `whatif` fails on Apple MPS (no float64); CPU and CUDA are the tested devices.
