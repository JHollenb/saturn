# Saturn

This repository holds two Python packages for taking apart a neural network while it runs:

- **Saturn** (`model-runtime`, import `saturn`) is a reverse-engineering toolkit for neural
  networks. It loads a model through an adapter and exposes it as a program you can address and
  execute step by step: named state at each stop, a declared map of that state, symbols, watches,
  declared interventions, and execution you can snapshot, branch, replay and restore.
- **mdb** (`model-debugger`, import `mdb`) is an interactive debugger built on Saturn. It attaches to
  a Hugging Face decoder (Qwen2, Qwen3, Llama or Mistral) and lets you step through each layer one
  native operation at a time, set breakpoints and watches, edit values, checkpoint and rewind.

If you know reverse-engineering tools: Saturn plays roughly the role Ghidra plays for compiled
binaries, and mdb the role gdb plays for a running process. The comparison is loose. Saturn does
not decompile weights into readable code, and it does not find circuits or features on its own.
Its analysis is dynamic: every result comes from running the model's own code, and it needs an
adapter for each model family. mdb has no source lines; the place where it stops is a named
intermediate value inside a layer, and it runs one prompt at a time.

The repository is named `saturn` (`github.com/JHollenb/saturn`). The Python distribution at the
root is `model-runtime`, with import name `saturn` and command `saturn`; mdb's distribution is
`model-debugger`, with import name and command `mdb`. Until 0.5.0 / 0.4.0 they were
`saturn-pub` (import `saturn_pub`, command `saturn-pub`) and `mdb-runtime`; see the
[changelog](https://github.com/JHollenb/saturn/blob/main/CHANGELOG.md) for the migration.

## Terms

- **Session**: one execution of a model under Saturn's control (`saturn.Session`).
- **Slot**: a named piece of model state at a stop, such as `hidden` or `tokens`. Each adapter
  declares its slots.
- **Port**: a named intermediate value inside a decoder layer, such as the attention weights.
  mdb addresses ports as `L<layer>.<name>`, for example `L1.p`.
- **Cut** (`StateCut`): a fingerprinted snapshot of all state needed to continue execution. You
  can fork, restore or replay from a cut, including in a fresh process.
- **Receipt**: a fingerprinted record of one operation (a step, an edit, a restore).
- **Native**: the model's own code and weights, run unmodified. Saturn and mdb measure effects by
  running the native model, not a copy or approximation of it.

## Packages

| Package (PyPI) | Import | Command | Location | Version |
| --- | --- | --- | --- | --- |
| [`model-runtime`](https://pypi.org/project/model-runtime/) | `saturn` | `saturn` | repository root | 0.5.0 |
| [`model-debugger`](https://pypi.org/project/model-debugger/) | `mdb` | `mdb` | [`packages/mdb`](https://github.com/JHollenb/saturn/blob/main/packages/mdb/README.md) | 0.4.0 |

mdb depends on `model-runtime` (`>=0.5.0,<0.6`). Its stepper drives a `saturn.Session` over
Saturn's decoder adapter, and it reuses Saturn's sessions, cuts and value digests. Saturn does not
import mdb and installs without it.

Which to install:

- To debug a Qwen2, Qwen3, Llama or Mistral model interactively, port by port, install **mdb**.
  It brings `model-runtime` with it.
- To script interventions, branches and replay in Python, to work with other families (GPT-2,
  Pythia, Gemma-2, Mamba, FLUX), or to use reversible training or the circuit-tracer integration,
  install **Saturn**.

## Install

Python 3.10 or newer; CPU is supported. Both packages are available on PyPI, `model-runtime`
from 0.5.0 and `model-debugger` from 0.4.0:

```bash
pip install "model-runtime[ar]"                 # Saturn with language-model support
pip install "model-debugger[autoregressive]"    # mdb; brings model-runtime with it
```

Saturn's extras: `ar` for language models, `diffusion` for FLUX, `train` for reversible training,
`interop` for the SAELens / TransformerLens example. A bare `pip install model-runtime` has no
PyTorch and supports metadata inspection and JSON-only custom adapters.

Saturn, from a checkout:

```bash
git clone https://github.com/JHollenb/saturn
cd saturn
python -m venv .venv
source .venv/bin/activate
pip install -e '.[ar,diffusion,train,dev]'
```

With uv: `uv sync --extra ar --extra diffusion --extra train --extra dev` (the checkout selects
Python 3.12 for uv). Install only the extras you need.

mdb, from the same checkout:

```bash
pip install . "./packages/mdb[autoregressive]"
# or, to edit the code:
pip install -e . -e "./packages/mdb[autoregressive]"
```

mdb's `autoregressive` extra brings torch, transformers and accelerate; `serve` adds the web
viewer, `interop` adds TransformerLens and nnsight, `s3` adds an S3 checkpoint store, `diffusion`
adds diffusers. The [mrun-pub](https://github.com/JHollenb/mrun-pub) job-scheduler client is not
an extra (PyPI does not accept Git dependencies); the debugger itself does not need it, and
`pip install "mrun-pub @ git+https://github.com/JHollenb/mrun-pub"` installs it. The wheel on
PyPI carries the built web viewer; in a checkout it is not checked in and must be built with npm
before `mdb serve` can show it. Details: [mdb installation](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/INSTALL.md).

## Quick start

Both steps run on a laptop CPU with random tiny models. Nothing is downloaded beyond the pip
packages, and the numbers mean nothing; they show the mechanics.

```bash
pip install "model-debugger[autoregressive]"    # installs mdb and Saturn (model-runtime)
```

1. Debug interactively with mdb. Start a session on four token ids, run to the attention weights
   of layer 1, print them, checkpoint, step on, and rewind:

   ```
   $ mdb engine tiny:qwen2 --tokens "1 5 9 3"
   (mdb) until L1.p
   (mdb) print top=2
   (mdb) checkpoint pre
   (mdb) step
   (mdb) restart pre
   (mdb) quit
   ```

   A longer session with its output is in the [mdb example](#mdb-example) below, and the
   command list is in the [mdb README](https://github.com/JHollenb/saturn/blob/main/packages/mdb/README.md#verbs).

2. Script the same kind of experiment with Saturn. Save the [Saturn example](#saturn-example)
   below as `demo.py` and run `python demo.py`: it stops a tiny Qwen2 after layer 0, snapshots
   the state, zeroes the hidden state on one branch, runs both branches forward with the model's
   own code, and compares them.

To use a real model, pass a checkpoint directory or the name of a model already in your local
Hugging Face cache: `mdb engine <model> "your prompt"`, or `saturn.adapters.load(<path>)` in
Python. The families that work are listed under [Supported models](#supported-models-saturn).

## Saturn features

Each item names the code that implements it. Paths are under `src/saturn/`.

**Load a model**

- `adapters.load(path_or_model)` picks an adapter from the checkpoint's `model_type`;
  `adapters.supported_families()` lists them.
- Adapters: `DecoderAdapter` (`adapters/decoder.py`: gpt2, gpt_neox, phi, llama, mistral, mixtral,
  gemma, gemma2, qwen2, qwen3), `QwenAdapter` (`adapters/qwen.py`), `MambaAdapter`
  (`adapters/mamba.py`), `Flux2KleinAdapter` and `Flux1Adapter` (`adapters/flux2.py`,
  `adapters/flux1.py`). Each has a `tiny()` constructor that builds a random model offline. An
  adapter refuses a model config outside its rules and names the rule.
- Write your own adapter by subclassing `Adapter` (`core.py`); `GenericJSONAdapter`
  (`program.py`) runs JSON-only state without PyTorch. Guide: [docs/adapters.md](https://github.com/JHollenb/saturn/blob/main/docs/adapters.md).
- Block-streamed residency (`residency="streamed"`, `adapters/_residency.py`) keeps weights in
  host memory and copies one block at a time to the GPU, so a model larger than the card can be
  stepped. See [below](#block-streamed-residency).

**Address the program**

- `ExecutionPoint` (`contracts.py`): where execution is stopped (family, step, phase, operator,
  before/after).
- `SurfaceManifest` and `SlotSpec`: the declared map of state at a stop, with each slot's role,
  whether it is writable, its producer and consumer, and what a write invalidates.
- `TransitionSpec`: the declared reads and writes of the next native operation.
- `StateAddress`: a slot plus an optional index into it.
- `NumericalContract`: what "exact" means for this adapter (same-program exact, bounded numeric,
  or behavior observed).
- `numerics.py`: the PyTorch settings that can change results bit for bit (TF32, thread count,
  deterministic algorithms, float32 matmul precision, reduced-precision reductions) are bound
  into the execution contract that each cut's fingerprint covers. If a live setting drifts,
  Saturn refuses to run and names the field.

**Run, stop and branch**

- `Session.continue_(steps)` and `Session.step(granularity="transition"|"token"|"denoise")`
  advance native execution; `Session.probe(controller)` runs a read-only probe that stops at a
  declared port (`PortStop`).
- `Session.inspect()` returns a `Frame`; `Session.read(slot)` and `Session.read_port(address)`
  read values.
- `Session.capture()` returns a `StateCut`; `fork`, `from_cut`, `replay`, `restore`, `commit`,
  `abort` and `compare` branch from it, return to it and compare branches.
- `store.LocalStore` saves cuts and receipts to disk, loads them in another process, and
  exports and imports the cut graph. `program.ReplayBundle` seals a measured program, its cuts,
  receipts, environment and adapter provenance so a fresh process can verify and restore it.
- `shared_store.SharedStore` shares immutable tensor files across stores by hardlink.

**Intervene**

- `Act.replace`, `Act.add` (with a dose), `Act.zero`, `Act.patch` and `Act.register_operation`
  for custom operations (`core.py`). `Session.apply(act)` returns a `Receipt`.
- `program.Program` replays measured interventions on a new recipient within declared support.
- `route.MetadataDeltaRoute`, `DeltaCard` and `apply_delta`: a catalog of candidate deltas you
  select by tag before loading any tensor bytes, then apply, compare with native and roll back
  exactly. Command: `saturn route validate|select|show`. Guide: [docs/route.md](https://github.com/JHollenb/saturn/blob/main/docs/route.md).
- `writers.fit_low_rank_writer`: fits a small low-rank state writer from paired cuts
  (supervised fitting; its effect on the model has to be measured separately).

**Observe and analyze**

- `observers.Observer`, `Watchpoint` and `WatchEvent`: per-branch watches on a slot (`change`,
  `gt`, `lt`, `nonfinite`) that keep a cut at each hit.
- `symbols.SymbolBinding` and `SymbolTable`: names you bind to state locations, qualified by
  model, execution point and context, with evidence and a status; saved as a sidecar tied to a
  cut. `structural_symbols` lists the adapter-declared slots; `backtrace` walks recorded reads
  and writes back from a slot. Symbols are declared, not inferred.
- `causal.CausalPath` and `PortObservation`: route-and-effect records with first divergence,
  repair and collateral.
- `paths.Trajectory`, `PathSchedule` and `compare_trajectories`: timed interventions over a run
  and the first recorded divergence between two runs.
- `investigation.Investigation`: causal panels, several intervention arms from one parent.
- `dependencies.DependencyGraph`: the exact set of cells a change dirties, and reuse of the rest.
- `trial.arbitrate` (Instrument Trial): grades a reading from another method (patching, probe,
  cosine, SAE) against the native continuation as agree / invert / inconclusive under a frozen
  `DecisionRule`. Guide: [docs/trial.md](https://github.com/JHollenb/saturn/blob/main/docs/trial.md).
- `interop.circuit_tracer`: takes a circuit-tracer attribution graph and re-runs each selected
  edge (`native_edge_test`) and feature group (`native_group_intervention`) as a native
  intervention on the real weights, then seals an `EdgeVerdictTable` that `verify_edge_bundle`
  can re-check offline. Guide: [docs/circuit-tracer.md](https://github.com/JHollenb/saturn/blob/main/docs/circuit-tracer.md).
- SAELens and TransformerLens: an example, not a library module
  ([`examples/interop_saelens.py`](https://github.com/JHollenb/saturn/blob/main/examples/interop_saelens.py), [docs/interop.md](https://github.com/JHollenb/saturn/blob/main/docs/interop.md)).

**Train reversibly**

- `training.TrainingTransaction`: run an update interval, score it, and promote or restore the
  registered state (model, optimizer, sampler cursor and caller-registered caches) under a
  `PromotionPolicy`, with a chain of decision receipts. Guide: [docs/training.md](https://github.com/JHollenb/saturn/blob/main/docs/training.md).

**Command line**

- `saturn debug [--family ar|diffusion] [--script FILE]` (`cli.py`): a small REPL with
  step, next, continue, break, watch, read, capture, fork, zero/add/replace, compare, restore,
  commit, replay, save and load. It runs only on the built-in random tiny models; use the Python
  API or mdb for real weights.
- `saturn inspect DIR DIGEST`: verify a saved descriptor without PyTorch.

### Saturn example

Runs offline on a random tiny Qwen2 that is built in memory:

```python
from saturn import Act
from saturn.adapters.qwen import QwenAdapter

adapter = QwenAdapter.tiny()  # offline, random native Qwen2; no download
session = adapter.session([5, 7, 11])
session.continue_()  # token embedding boundary
session.continue_()  # native decoder layer 0
parent = session.capture()
candidate = session.fork(parent)
candidate.apply(Act.zero("hidden"))
adapter.generate(candidate, tokens=2)
native = session.fork(parent)
adapter.generate(native, tokens=2)
comparison = native.compare(candidate)
session.commit(candidate)  # explicit decision; no automatic scientific verdict
session.restore(parent)  # verified restoration; retained futures stay intact
```

A step is one adapter transition; `adapter.generate` is a helper that runs a token budget.
A cut holds the model identity, the execution contract and all declared continuation state.
"Exact" means a named state boundary and numerical program, not agreement across all kernels.

More offline examples are in [examples/](https://github.com/JHollenb/saturn/blob/main/examples/README.md) (for instance `ar_debug.py`,
`debugger_replay.py`, `software_debugger.py`, `debugging_repair.py`, `diffusion_debug.py`,
`instrument_trial.py`, `reversible_training.py`) and [notebooks/](https://github.com/JHollenb/saturn/blob/main/notebooks/README.md). They run
random tiny models and show mechanics only, not pretrained behavior. Output goes to `outputs/`.

## mdb features

Each item names the code that implements it. Paths are under `packages/mdb/src/mdb/`. The full
reference, with real output for every verb, is the [mdb README](https://github.com/JHollenb/saturn/blob/main/packages/mdb/README.md).

**Attach**

- `mdb engine MODEL [PROMPT]` (`cli.py`, `repl/`): the REPL. `MODEL` is a checkpoint directory,
  the name of a model in the local Hugging Face cache, `tiny:qwen2|qwen3|llama|mistral`, or the
  address of a running `mdb serve`. Nothing is downloaded.
- Python: `mdb.attach(model, tokenizer)` and `mdb.open_tiny(family)` return a `Debugger`
  (`ops/debugger.py`); `Debugger.run(tokens)` starts a run. Every REPL verb is also an op in one
  registry (`ops/registry.py`) that takes and returns JSON; `--json` prints those results.
- Port programs for Qwen2, Qwen3, Llama and Mistral (`engine/ports.py`, `FAMILIES`). Each layer
  is split into named ports (layer input `h`, `q`, `k`, `v`, scores `s`, attention weights `p`,
  attention output `o`, MLP output `m`, layer output `h_out`, and others), plus key/value cache
  cells `cache.L<l>.k|v`. A config the port program does not match is refused at attach.
- Limits: one prompt at a time (batch 1), eager attention, eval mode, CPU or CUDA.

**Move**

- `step [N] [port|sublayer|layer|token]`, `next`, `finish`, `until ADDR`, `advance`,
  `continue`, `feed` (force token ids), `seek` (`ops/builtin.py`, `ops/inspect.py`).
- `reverse-step`, `reverse-next`, `reverse-finish`, `reverse-continue`.
- `checkpoint NAME` and `restart NAME` (about 1 KB per checkpoint).

**Stop**

- `break PATTERN [if CONDITION]`, `tbreak`, `condition`, `ignore`, `enable`, `disable`,
  `delete`. Patterns match port addresses such as `L*.p` or `t5.L1.o`.
- `watch ADDR [change|level|edge] [if PREDICATE]`; `display ADDR` shows a value after every stop.

**Inspect**

- `print`, `x` (raw slice), `where`, `list` (the layer's operator text with the cursor marked),
  `backtrace` (producer chain of a port), `up`, `down`, `frame`, `info`.
- Every number carries an authority label (`measured`, `derived-exact`, `derived-local`,
  `bound`, `supplied`) that says how it was obtained.

**Edit**

- `set ADDR = VALUE|ADDR|RUN:ADDR [replace|add|scale|mix DOSE]` stages an edit at a port or a
  cache cell, including a value taken from another run; `commit` and `abort` (`ops/builtin.py`).
- `Run.hold(...)` (`engine/run.py`, `engine/holds.py`) keeps attention weights, norm scales or
  cells at a reference run's values.

**Predict and measure**

- `forecast` seals a prediction of a later value before native code runs; `verify` compares it
  with what the model computed (`ops/predict.py`, `analysis/predict/`).
- `whatif ADDR = VALUE --consumer C` predicts, then measures natively, the change an edit causes
  in a consumer, and leaves the session where it was.
- `compare A B` measures base, A, B and A+B and their interaction. `sweep PORT = RUN --consumer C`
  patches a port from another run at every (row, layer) and tabulates the effect (activation
  patching, `ops/sweep.py`).
- `explain M[a,b]` splits a logit difference exactly into contributions, with a measured
  remainder.
- `reads SOURCE` lists which attention reads carry a row into a consumer, with a causal verdict.
- `circuit CONSUMER` builds a circuit record from the exact decomposition; `circuit test`
  measures it by native patching from a reference run.
- `symbols`, `symbol` and `candidates`: a symbol table at the cursor (bindings, definition sites,
  lifetimes, readers) and named symbols declared from a transplant (`ops/inspect.py`,
  `analysis/symbols/`).
- `each SET: OP` runs any verb over a prompt set, one run per prompt, with a summary
  (`ops/sets.py`).
- `Debugger.branches` (`analysis/measure/branches.py`) and `Debugger.pool`
  (`analysis/measure/pools.py`): several arms from one checkpoint with a shared noise floor and
  built-in null arms; sealed sets of donor values.

**SAE features**

- `sae load`, `features ADDR`, `feature ID` (`ops/features.py`, `analysis/features/`): read
  residual SAEs and transcoders from local files, split a value into features plus an error term
  that is always shown, and edit by feature. Feature tables can link to Neuronpedia
  (`core/neuronpedia.py`). mdb does not train SAEs.

**Save, share and record**

- Projects (`--project DIR`) make checkpoints durable: `Debugger.checkpoint`,
  `Debugger.run_from`, and `export NAME to=DIR` / `Debugger.export_bundle` to move a checkpoint
  and its records to another project. Stores can be a directory or `s3://` (`core/checkpoint_store.py`).
- Sealed records (schema `mdb-record-v3`) with custody (`Debugger.custody`, `Debugger.records_to`,
  `core/custody.py`); `mdb records migrate|verify PATH` (`core/migrate.py`).

**Passive capture**

- `mdb.trace(model, ports=[...])` (`engine/trace.py`) records ports during a forward pass your own
  code runs (any batch size, sdpa, `generate`), without changing the logits. It cannot step or
  edit.

**Interop**

- `mdb.interop` (`interop/`, extra `interop`): maps ports to TransformerLens hook names and
  nnsight paths, imports a TransformerLens cache as another run, runs mdb edits batched through
  nnsight, and re-measures another tool's claimed effect natively (`interop.verify`).

**Web viewer and remote sessions**

- `mdb serve --project DIR` (`serve/`, extra `serve`) serves a recorded project in the browser
  (timeline, graph, symbols, records). With `--tiny` or `--model` it also holds a live debugger
  that the page and `mdb engine http://HOST:PORT` drive through a JSON API. It has no
  authentication and binds to loopback by default.

**Configuration and checks**

- `mdb config show|explain|init|check` (`repl/config.py`): defaults in a user or project TOML file.
- `python -m mdb.engine.selfcheck` (`engine/selfcheck.py`): exactness, probe-consistency and
  rewind checks of port stepping on a tiny or real model, with per-operation timings.

**Experimental**

- `mdb.machines.x86` (`machines/x86/`): the same debugger verbs over an x86-64 binary executed by
  torchx86. It needs external tools that are not part of this repository.
- The older lane-era commands (`mdb lanes VERB`) come from a separate `mdb-lanes` plug-in that
  lives in the maintainers' research repository and is not published. Without it, `mdb lanes`
  says so and exits with status 2.

### mdb example

A REPL session on a random 2-layer Qwen2 built in memory (CPU, nothing downloaded; its numbers
mean nothing). It stops inside layer 1, checkpoints, stages an edit, runs to the logits, and
rewinds:

```
$ mdb engine tiny:qwen2
(mdb) start 1 5 9 3
t3.L0.h  h = layer input (residual stream)  {P01}
(mdb) until L1.p
t3.L1.p  p = softmax(s, float32).to(dtype) (native attention weights)  {P05 P06 P07 P08 P09}
(mdb) checkpoint pre
checkpoint pre at t3.L1.p (750 bytes)
(mdb) set L1.m = 0 scale
staged at t3.L1.m: m scale 0 [supplied] (not fired yet)  (1 staged)
(mdb) until logits
t3.logits  logits = lm_head(fn)
(mdb) print logits top=3
t3.logits  bfloat16 [1, 32]  (batch, vocab)
  norm 0.39659 min -0.16699 max 0.13477 mean -0.0077629 abs_max 0.16699 [measured, under edit t3.L1.m]
  top: [0,20] 0.13477, [0,22] 0.10352, [0,10] 0.10156 [measured, under edit t3.L1.m]
  pointer occurrence ~stepped sha256 88df038247cb2036 cut 8e2b0ef987d2
(mdb) restart pre
t3.L1.p  p = softmax(s, float32).to(dtype) (native attention weights)  {P05 P06 P07 P08 P09}
(mdb) info edits
staged at t3.L1.p: none
```

The `cut` fingerprint changes from run to run. The same in Python:

```python
import mdb

dbg = mdb.open_tiny("qwen2")                 # or mdb.attach(model, tokenizer)
run = dbg.run([1, 5, 9, 3])                  # prefill 3 tokens; cursor at t3.L0.h
run.until("L1.p")                            # stop inside layer 1 at the attention weights
saved = run.checkpoint("pre")
run.set("L1.m", 0.0, "scale")                # stage an edit further down the same layer
print(run.until("logits"), run.read()[0, :3])
print(run.restore(saved), run.edits)         # back at t3.L1.p, nothing staged
```

Timings and results on real models (Qwen2.5-1.5B, SmolLM2-360M) are in the mdb README under
[Measured on a real model](https://github.com/JHollenb/saturn/blob/main/packages/mdb/README.md#measured-on-a-real-model).

## Supported models (Saturn)

mdb supports Qwen2, Qwen3, Llama and Mistral, as listed above. The rest of this section is about
Saturn's adapters.

### Language models

`saturn.adapters.load(path_or_model)` dispatches by `model_type`. Autoregressive decoder
families run through `adapters/decoder.py` (Qwen2 also through the dedicated `adapters/qwen.py`);
Mamba-1 runs through `adapters/mamba.py`. Every adapter uses eager attention, batch one, and greedy
decoding, and refuses an out-of-rule config by naming the rule. Real-weight rows below were
measured fp32, `tf32` off; each reproduced the native 16-token greedy decode exactly and replayed a
mid-layer cut exactly in a fresh interpreter. These numbers were measured by the maintainers; the
research repository that holds the result files is not published. The gemma2 row is the adapter
validation of the circuit-tracer run described [below](#circuit-tracer-on-gemma-2-2b).

| Family | Adapter | Real-weight checkpoints (max abs logit Δ vs native) | Parity | Limits |
| --- | --- | --- | --- | --- |
| gpt2 | Decoder | gpt2 — macOS arm64 CPU (1.8e-4) | 16/16 greedy exact, fresh-process replay exact | learned absolute positions; gelu_new; eager |
| gpt_neox (Pythia) | Decoder | pythia-70m/160m/410m (1.6e-5 / 1.7e-6 / 3.8e-6) | 16/16 greedy exact, replay exact | MHA, parallel residual, partial rotary; untied |
| llama | Decoder | SmolLM2-360M (2.2e-5); Llama-3.2-1B (1.1444e-5; bf16 0.15625) | 16/16 greedy exact, replay exact; Llama-3.2-1B bf16 16/16 greedy exact | `pretraining_tp==1`; default or `llama3`-scaled RoPE (other scaled types refused) |
| qwen2 | Qwen / Decoder | Qwen2.5-0.5B (1.8e-5) | 16/16 greedy exact, replay exact | full attention only, no sliding window |
| qwen3 | Decoder | Qwen3-0.6B (1.4e-5) | 16/16 greedy exact, replay exact | attention qk-norm required |
| mamba (Mamba-1) | Mamba | mamba-130m/370m-hf (1.0e-4 / 9.4e-5) | 16/16 greedy exact, replay exact; single-token zero-state step bit-exact | no attention/positions; numeric (not bit-exact) parity |
| phi | Decoder | tiny fixture only | tiny-fixture parity | no cached checkpoint available |
| mistral | Decoder | tiny fixture only | tiny-fixture parity | only Mistral-7B cached (exceeds the 4080 VRAM guardrail); accepted only while context <= `sliding_window` |
| mixtral | Decoder | tiny fixture only | bounded MoE parity | no cached checkpoint available |
| gemma (Gemma-1) | Decoder | tiny fixture only | tiny-fixture parity | no cached checkpoint available |
| gemma2 (Gemma-2) | Decoder | gemma-2-2b — CPU, circuit-tracer run (1.6e-5) | 16/16 greedy exact, replay exact | soft-capped attention/logits; alternating local/global sliding-window (context ≤ `sliding_window`); GeGLU; pre+post norms; tied, scaled embeddings |

Real-weight runs used cached checkpoints on an RTX 4080 (16 GB) machine via one batched job plus a
supplementary pythia job; gpt2 was measured on macOS arm64 CPU because it was not cached on that
machine, and gemma-2-2b fp32 on CPU in the circuit-tracer run. phi, gemma, mixtral, and mistral have
no usable cached checkpoint (mistral only as a 7B that exceeds the VRAM budget), so they are
exercised by the tiny-fixture suite only.

Llama-3.2-1B (`rope_type: llama3`, factor 32) was measured later, in one job on the same RTX 4080
host: torch 2.13.0+cu130, transformers 5.13.1, eager attention, `tf32` off. The weights came from
the ungated mirror `unsloth/Llama-3.2-1B` at revision `9535bd9b1d1dea6acafbdc4813b728796aeb28da`
(`model.safetensors` sha256 `68a2e4be76fa709455a60272fba8e512c02d81c46e6c671cc9449e374fd6809a`,
checked in the job). On an 11-token prompt the fp32 max abs logit Δ was 1.1444091796875e-5, the
16-token greedy decode matched native, and a mid-layer cut replayed exactly in a fresh
interpreter. The checkpoint dtype, bf16 on CUDA, gave a Δ of 0.15625 and the 16-token greedy
decode also matched native. The model's `inv_freq` buffer equals transformers'
`_compute_llama3_parameters` bitwise, and the scaling moves 17 of its 32 frequencies. In the same
job mdb's port selfcheck passed in fp32 and in bf16: 288 stop probes, 0 mismatches, observed
stepping byte-identical to plain stepping.

### Diffusion (FLUX)

Diffusion adapters step the native FLUX transformer one projection / joint block / single block /
readout at a time with the native flow Euler update and VAE. Rows below were measured by the
maintainers, bf16, 512×512, 4 steps on an RTX 4080 (16 GB); "exact" means every per-step latent
digest is equal.

| Family | Adapter | Real-weight checkpoint | Stepped = native | Streamed = resident | Fresh-process replay | Streamed peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| FLUX.2 Klein-4B | `Flux2KleinAdapter` | real weights | exact | exact | exact | 0.65 GB |
| FLUX.2 Klein-9B | `Flux2KleinAdapter` | real weights | exact | — (does not fit resident) | exact | 1.07 GB |
| FLUX.1-schnell | `Flux1Adapter` | real weights | exact | — (does not fit resident) | exact | 0.81 GB |
| FLUX.1-dev | `Flux1Adapter` | tiny fixture only | tiny-fixture parity | — | — | no real checkpoint available |
| FLUX.2 Klein 9B-KV | — | refused with a reason | — | — | — | reference-KV trajectory ABI |

Text-only, batch one; no reference images, CFG, or LoRA. See
[FLUX diffusion families](https://github.com/JHollenb/saturn/blob/main/docs/diffusion-families.md).

### Block-streamed residency

Every language-model adapter and both FLUX adapters accept `residency="streamed"`: frozen weights
stay in host memory and one native block at a time is copied to the GPU, so a model larger than
the card can be stepped and debugged. Streamed output equals resident output bitwise on the same
device wherever the model fits resident. Measured by the maintainers on an RTX 4080 (16 GB), a
Qwen3-8B bf16 decode peaks at 1.21 GB streamed and reproduces the 16-token greedy decode exactly.
It is slow (0.5 tok/s for the streamed 8 B) and meant for debugging, not serving. Details, the
measured table and the transport options (`pin_host`, `prefetch`, `host_embedding`):
[docs/block-streamed-residency.md](https://github.com/JHollenb/saturn/blob/main/docs/block-streamed-residency.md).

### circuit-tracer on gemma-2-2b

The circuit-tracer integration was run by the maintainers on real `google/gemma-2-2b` weights
with the Gemma Scope transcoders, against a panel preregistered before the run (56 candidates /
7 task families; admission = native greedy top-1 equals the target; `top_k = 20`; thresholds
frozen). **50 of 56 prompts admitted**. Steering the graph's top-20 features to −2× flips the
native top-1 on **45 of 50** prompts, and zero-ablating them flips **15 of 50** (every multi-hop
prompt); a matched-random set of 20 features flips 20 and 5. On **1000 single-feature edges**
native effects agree with circuit-tracer's own predicted drop **84.6 % of the time (95 % CI
82.4–86.8 %)** with a single inversion; agreement is near-total on direct-recall families and
lowest on compositional ones (multi-hop 58.1 %, translation 68.6 %). Where the graph's group
predictions miss, they mostly *under*-predict the real model, worst on multi-hop prompts;
circuit-tracer's unconstrained intervention mode is the most accurate and its direct-effects mode
the least. Transcoder **error nodes** carry 11–19 % of node influence the feature circuit never
exposes. A first run mis-dosed the native interventions (an activation-indexing bug, now fixed
and regression-tested) and its group conclusions were withdrawn. Limits: single-GPU, greedy,
batch-one, fp32 native vs bf16 replacement; agreement is measured against circuit-tracer's *own*
predicted drop, not ground-truth causal necessity. The adapter's block-streamed path reproduces
the resident forward **bitwise** on these weights (max logit Δ 0.0, 2.4 GB vs 10.6 GB peak VRAM).
The research repository with the per-edge results is not published.

## Guides

Start with the [documentation index](https://github.com/JHollenb/saturn/blob/main/docs/README.md).

mdb:

- [mdb README](https://github.com/JHollenb/saturn/blob/main/packages/mdb/README.md): every verb, ports, addresses, predictions, known limits
- [Installation and extras](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/INSTALL.md), [configuration](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/CONFIG.md),
  [releases](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/RELEASING.md)
- [Branches, pools, holds and checkpoints](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/BRANCHES-POOLS-HOLDS.md),
  [records](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/RECORDS.md), [interop](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/INTEROP.md),
  [performance](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/PERFORMANCE.md)
- [A real model on CPU](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/REAL-MODEL-CPU.md) and [examples](https://github.com/JHollenb/saturn/blob/main/packages/mdb/examples/README.md)

Saturn:

- [When to use each capability](https://github.com/JHollenb/saturn/blob/main/docs/usage.md), [examples](https://github.com/JHollenb/saturn/blob/main/examples/README.md),
  [notebooks](https://github.com/JHollenb/saturn/blob/main/notebooks/README.md)
- [Architecture and scope](https://github.com/JHollenb/saturn/blob/main/docs/architecture.md), [capabilities and numerical contracts](https://github.com/JHollenb/saturn/blob/main/docs/capabilities.md),
  [runtime and memory scope](https://github.com/JHollenb/saturn/blob/main/docs/runtime-memory-scope.md)
- [Debugger](https://github.com/JHollenb/saturn/blob/main/docs/debugging.md), [symbols, provenance and debugging repair](https://github.com/JHollenb/saturn/blob/main/docs/debug-symbols-paths.md)
- [Experiments and programs](https://github.com/JHollenb/saturn/blob/main/docs/experiments.md), [reversible training](https://github.com/JHollenb/saturn/blob/main/docs/training.md)
- [Write an adapter](https://github.com/JHollenb/saturn/blob/main/docs/adapters.md), [pretrained model recipes](https://github.com/JHollenb/saturn/blob/main/docs/pretrained.md),
  [FLUX diffusion families](https://github.com/JHollenb/saturn/blob/main/docs/diffusion-families.md), [block-streamed residency](https://github.com/JHollenb/saturn/blob/main/docs/block-streamed-residency.md)
- [SAELens and TransformerLens](https://github.com/JHollenb/saturn/blob/main/docs/interop.md), [circuit-tracer](https://github.com/JHollenb/saturn/blob/main/docs/circuit-tracer.md),
  [Instrument Trial](https://github.com/JHollenb/saturn/blob/main/docs/trial.md), [metadata-delta route](https://github.com/JHollenb/saturn/blob/main/docs/route.md),
  [writer demonstration](https://github.com/JHollenb/saturn/blob/main/docs/writer-demo.md)
- [Repository layout and independent builds](https://github.com/JHollenb/saturn/blob/main/docs/monorepo.md), [release validation](https://github.com/JHollenb/saturn/blob/main/docs/validation.md),
  [extraction provenance](https://github.com/JHollenb/saturn/blob/main/PROVENANCE.md)

## Development

```bash
pytest -q
ruff check .
python -m build
```

mdb has its own test suite under `packages/mdb` ([mdb installation](https://github.com/JHollenb/saturn/blob/main/packages/mdb/docs/INSTALL.md#tests-and-building)).
Before changing code, read [CONTRIBUTING.md](https://github.com/JHollenb/saturn/blob/main/CONTRIBUTING.md): layout, setup, versioning and
releases, testing and bit-identity rules, adding a model family, and where to file issues.

Apache 2.0. Model weights and upstream libraries keep their own licenses.
