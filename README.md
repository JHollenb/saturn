# Saturn

**Run models as inspectable, branchable software.**

Saturn wraps native model execution with typed state, declared interventions, reproducible
continuations, and reversible training. A researcher can stop at a layer or denoising step,
change one carrier, run the real remaining model, compare futures, and commit or restore.

```text
capture → fork → inspect → intervene → native continuation → compare → commit / restore
```

This repository contains two independently installable packages:

| Package | Location | Use it for |
| --- | --- | --- |
| `saturn-pub` (`saturn_pub`) | Repository root | Local model experiments, causal interventions, interpretability integrations and reversible training |
| [`mdb-runtime` (`mdb`)](packages/mdb/README.md) | `packages/mdb` | A gdb-style debugger for Hugging Face decoders: step native layers port by port, edit, checkpoint, rewind, sealed predictions ([releases](packages/mdb/docs/RELEASING.md)) |

The Saturn toolkit uses public dependencies and needs no fleet services or credentials.
MDB's optional scheduler and diffusion integrations use the public
[mrun-pub](https://github.com/JHollenb/mrun-pub) execution package. MDB depends on the public `saturn_pub` core and reuses its sessions, symbols and observers; the Saturn-pub core remains independent of MDB.
Model weights and local result archives are not bundled. See [the repository guide](docs/monorepo.md)
for installation, independent validation and migration details.
Research built on these packages (experiment recipes and results, the lane-era `mdb-lanes`
plug-in, the evidence plane and other research subpackages) lives in the separate
[saturn-lab](https://github.com/JHollenb/saturn-lab) repository, which is not a supported library.

## Install

Python 3.10+, CPU supported. From this checkout:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[ar,diffusion,train,dev]'
```

With uv: `uv sync --extra ar --extra diffusion --extra train --extra dev`.
The checkout selects Python 3.12 for uv; the package also supports Python 3.10+.
The checked-in lockfile pins a development environment; `pip` installs the public dependencies.
Install only `.[ar]`, `.[diffusion]`, or `.[train]` when you need one lane. Bare installation
supports metadata inspection and JSON-only custom adapters without importing PyTorch.
Add `.[interop]` for the SAELens / TransformerLens example.

Install MDB separately from this checkout with `pip install ./packages/mdb`, or
`pip install './packages/mdb[autoregressive]'` for caller-owned language models.
See [MDB installation](packages/mdb/docs/INSTALL.md) for its other extras.

## One complete transaction

```python
from saturn_pub import Act
from saturn_pub.adapters.qwen import QwenAdapter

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

Steps are adapter micro-transitions; `adapter.generate` is an AR token-budget helper.
Captured state includes model identity, execution contract, and all declared continuation state.
Exactness means a named state boundary and numerical program, not agreement across all kernels.

## Supported models

`saturn_pub.adapters.load(path_or_model)` dispatches by `model_type`. Autoregressive decoder
families run through `adapters/decoder.py` (Qwen2 also through the dedicated `adapters/qwen.py`);
Mamba-1 runs through `adapters/mamba.py`. Every adapter uses eager attention, batch one, and greedy
decoding, and refuses an out-of-rule config by naming the rule. Real-weight rows below were
measured fp32, `tf32` off; each reproduced the native 16-token greedy decode exactly and replayed a
mid-layer cut exactly in a fresh interpreter. Full numbers are in
[`experiments/family_validation/results.json`](https://github.com/JHollenb/saturn-lab/blob/main/experiments/family_validation/results.json)
in the saturn-lab research repository; the gemma2 row is the adapter validation of the
circuit-tracer run
([`experiments/circuit_tracer/summary.json`](https://github.com/JHollenb/saturn-lab/blob/main/experiments/circuit_tracer/summary.json),
`adapter_validation`).

| Family | Adapter | Real-weight checkpoints (max abs logit Δ vs native) | Parity | Limits |
| --- | --- | --- | --- | --- |
| gpt2 | Decoder | gpt2 — macOS arm64 CPU (1.8e-4) | 16/16 greedy exact, fresh-process replay exact | learned absolute positions; gelu_new; eager |
| gpt_neox (Pythia) | Decoder | pythia-70m/160m/410m (1.6e-5 / 1.7e-6 / 3.8e-6) | 16/16 greedy exact, replay exact | MHA, parallel residual, partial rotary; untied |
| llama | Decoder | SmolLM2-360M (2.2e-5) | 16/16 greedy exact, replay exact | `pretraining_tp==1`; default RoPE |
| qwen2 | Qwen / Decoder | Qwen2.5-0.5B (1.8e-5) | 16/16 greedy exact, replay exact | full attention only, no sliding window |
| qwen3 | Decoder | Qwen3-0.6B (1.4e-5) | 16/16 greedy exact, replay exact | attention qk-norm required |
| mamba (Mamba-1) | Mamba | mamba-130m/370m-hf (1.0e-4 / 9.4e-5) | 16/16 greedy exact, replay exact; single-token zero-state step bit-exact | no attention/positions; numeric (not bit-exact) parity |
| phi | Decoder | tiny fixture only | tiny-fixture parity | no cached checkpoint available |
| mistral | Decoder | tiny fixture only | tiny-fixture parity | only Mistral-7B cached (exceeds the 4080 VRAM guardrail); accepted only while context <= `sliding_window` |
| mixtral | Decoder | tiny fixture only | bounded MoE parity | no cached checkpoint available |
| gemma (Gemma-1) | Decoder | tiny fixture only | tiny-fixture parity | no cached checkpoint available |
| gemma2 (Gemma-2) | Decoder | gemma-2-2b — CPU, circuit-tracer run (1.6e-5) | 16/16 greedy exact, replay exact | soft-capped attention/logits; alternating local/global sliding-window (context ≤ `sliding_window`); GeGLU; pre+post norms; tied, scaled embeddings |

Real-weight runs used cached checkpoints on an RTX 4080 (16 GB) host via one batched job plus a
supplementary pythia job; gpt2 was measured on macOS arm64 CPU because it was not cached on that host,
and gemma-2-2b fp32 on CPU in the circuit-tracer run.
phi, gemma, mixtral, and mistral have no usable cached checkpoint (mistral only as a 7B that exceeds
the VRAM budget), so they are exercised by the tiny-fixture suite only. See
[family validation](https://github.com/JHollenb/saturn-lab/blob/main/experiments/family_validation/README.md).

### Block-streamed residency (debug a model larger than the card)

Every decoder family, the dedicated Qwen adapter, and Mamba take `residency="streamed"` (via
`load(path, residency="streamed", device="cuda")` or an adapter's `from_pretrained`/`tiny`). Frozen
weights stay in host memory and one native block -- embedding, each decoder/mixer layer, final
norm, lm_head -- is copied to the device at a time, so a 7B+ LM can be stepped and debugged layer
by layer on a 16 GB card. The key/value (Mamba conv/recurrent) cache stays resident on the
execution device; only frozen weights stream. The session grammar is unchanged
(capture/fork/Act/compare/commit/restore and fresh-process replay). Resident execution keeps the
historical zero-overhead path and byte-identical receipts; streamed execution adds a `residency`
field to the contract. Because `Tensor.to` is a byte-preserving move and `functional_call`
substitutes without mutating the module, **streamed output equals resident bitwise on the same
device wherever the model fits resident**. Rows measured fp32/bf16, `tf32` off, on an RTX 4080
(16 GB); exactness checks the 16-token greedy decode and a mid-layer fresh-process replay. Full
numbers and the plain-Python runner are in
[`experiments/lm_block_residency/`](https://github.com/JHollenb/saturn-lab/blob/main/experiments/lm_block_residency/README.md) in saturn-lab.

| Model | Adapter | Fits resident? | Streamed == native | Fresh-process replay | Peak VRAM (resident / streamed) |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B (fp32) | Decoder (qwen2) | yes | bitwise equal to resident (0.0 logit Δ), 16/16 greedy exact | exact | 1.90 GB / 0.53 GB (3.5x) |
| Qwen3-8B (bf16) | Decoder (qwen3) | not run resident (weights 15.26 GB of 15.54 GB usable) | 16/16 greedy exact vs accelerate CPU-offload reference | exact | — / 1.21 GB |

The 8 B weights alone (15.26 GB) take 98% of the 15.54 GB usable card (the result file's
`fits_resident: true` compares weight bytes to card memory only); a resident run was not attempted,
so there is no resident row to compare against. Streamed, its decode peaks at **1.21 GB**. For a
model compared without a resident run the reference is HF Transformers `generate` with
accelerate `device_map` CPU-offload (eager, same checkpoint and dtype, greedy) and the check is
exact equality of the generated token ids. Streaming trades speed for footprint: the per-layer
Python stepping over an external cache is already slower than a fused forward, and the host->device
copy adds more (0.5 tok/s for the streamed 8 B here), so it is a debugging/inspection path, not a
serving path. Streamed-vs-resident bitwise equality is proven on tiny fixtures for all families
(`tests/test_residency.py`) and on the resident-fitting real model above.

Three transport options, all off by default, change only when and which bytes cross the bus:
`pin_host=True` pins the host weights for asynchronous copies (CUDA only); `prefetch=True` (needs
`pin_host`) copies the predicted next block on a side CUDA stream while the current one computes
(modules under 4 MiB are copied inline); `host_embedding=True` gathers embedding rows in host
memory instead of streaming the whole table. The decoder and Qwen adapters take all three, Mamba
takes `pin_host`. The `residency` contract field records `prefetch` and `host_embedding` only
when on. Measured by the maintainers on a Qwen3-8B bf16 streamed decode: 0.685 tok/s without
`prefetch`, 1.058 with it, 1.072 with `host_embedding` as well; logits identical to pageable
streaming.

Diffusion adapters step the native FLUX transformer one projection / joint block / single block /
readout at a time with the native flow Euler update and VAE. A transformer that does not fit the
card runs **block-streamed**: weights stay in host memory and one native block is copied to the
device at a time. Rows below were measured bf16, 512×512, 4 steps on an RTX 4080 (16 GB); "exact"
means every per-step latent digest is equal. Reports and thumbnails are in
[`experiments/diffusion_family_validation/results/`](https://github.com/JHollenb/saturn-lab/blob/main/experiments/diffusion_family_validation/results/README.md)
in saturn-lab.

| Family | Adapter | Real-weight checkpoint | Stepped = native | Streamed = resident | Fresh-process replay | Streamed peak VRAM |
| --- | --- | --- | --- | --- | --- | --- |
| FLUX.2 Klein-4B | `Flux2KleinAdapter` | real weights | exact | exact | exact | 0.65 GB |
| FLUX.2 Klein-9B | `Flux2KleinAdapter` | real weights | exact | — (does not fit resident) | exact | 1.07 GB |
| FLUX.1-schnell | `Flux1Adapter` | real weights | exact | — (does not fit resident) | exact | 0.81 GB |
| FLUX.1-dev | `Flux1Adapter` | tiny fixture only | tiny-fixture parity | — | — | no real checkpoint available |
| FLUX.2 Klein 9B-KV | — | refused with a reason | — | — | — | reference-KV trajectory ABI |

Text-only, batch one; no reference images, CFG, or LoRA. See [FLUX diffusion families](docs/diffusion-families.md).

## Run offline examples

```bash
python examples/ar_debug.py
python examples/debugger_replay.py
python examples/software_debugger.py
python examples/debugging_repair.py
python examples/diffusion_debug.py
python examples/causal_panel.py
python examples/measured_program.py
python examples/dependency_reuse.py
python examples/reversible_training.py
python examples/structural_rewind.py
python examples/instrument_trial.py
saturn-pub debug --family ar
```

The tiny examples demonstrate mechanics on random native models and supplied synthetic tasks.
They do not demonstrate pretrained semantic capabilities. AR and diffusion share the session
grammar; their adapters own different physical state. Images and receipts go to `outputs/`.

`debugger_replay.py` records a readable layer-by-layer debugger walkthrough, compares two
futures, commits and restores, and verifies both futures from a saved cut in a fresh process.
Read `outputs/debugger-replay/walkthrough.md` after running it. The random diffusion images
are 8×8 mechanics fixtures; use the pretrained recipe for meaningful generated images.

`software_debugger.py` is the broad no-download proof: a parameter-free graph machine exposes
typed execution points and ports, fires branch-local watches at retained cuts, patches one live
memory cell while preserving the rest, compares native/candidate consumers, compiles measured
replay, emits a cut/receipt-linked causal path, deduplicates state pages, and restores a
data-bearing ReplayBundle into a fresh store. `structural_rewind.py` separately snapshots and
reopens graph/rules/memory/cursor futures through an empty-model, optimizer-free training boundary.

`debugging_repair.py` follows an early deletion through a supplied redundant-writer neural
circuit, observes native repair, suppresses that repair, measures collateral, and replays both
suffixes in fresh processes. [Symbols and causal paths](docs/debug-symbols-paths.md) explains
qualified symbols, operation backtraces, temporal schedules, and recovery-window comparisons.

`instrument_trial.py` arbitrates the same distributed-store ablation on the supplied
redundant-writer circuit under two declared readings: a naive single-site patching reading
inverts against the native consumer, and a consumer-gated reading agrees. See
[the trial guide](docs/trial.md).

## Research tools

[Hands-on notebooks](notebooks/README.md) show GDB-style model stepping, boundary
breakpoints, state inspection, intervention, rewind, and fresh-process replay.
[Runtime and memory scope](docs/runtime-memory-scope.md) maps what is included and what
remains outside this release.

The experiment recipes that used to live in `experiments/` (the complete FLUX.2
[writer experiment](https://github.com/JHollenb/saturn-lab/blob/main/experiments/flux2_writer/README.md), family validation, block
residency, the circuit-tracer flagship and more) are in the
[saturn-lab research repository](https://github.com/JHollenb/saturn-lab/blob/main/experiments/README.md), with their measured reference
results. They are research code built on this package, not part of it.

| Tool | Purpose |
| --- | --- |
| Session, Frame, Act, StateCut, Receipt | Native execution, declared changes, branches, custody |
| Local debugger | Step, inspect, read, capture, fork, intervene, continue, compare, restore |
| Observer and WatchEvent | Branch-local change/threshold/nonfinite watches with retained safe-point cuts |
| CausalPath and PortObservation | Model/parent/clock-validated route and effect evidence graph |
| SymbolBinding and SymbolTable | Context/clock-qualified read-only debug symbols and sealed sidecars |
| Trajectory and PathSchedule | Bounded temporal assays, first recorded divergence, observable recovery |
| FLUX.2 Klein and FLUX.1 adapters | Step native joint/single blocks resident or block-streamed, write text/image carriers, replay saved suffixes |
| Model loader | `adapters.load()` dispatches decoder, Mamba-1, and Qwen checkpoints by `model_type`; `residency="streamed"` steps a model larger than the device one native block at a time |
| SAELens / TransformerLens interop | Find a feature with their hooks, intervene on Saturn's aligned carrier, replay the receipt |
| circuit-tracer interop (`saturn_pub.interop.circuit_tracer`) | Take an attribution graph, re-run each feature edge (and whole-group ablate / −2× steer) as a native intervention on the real weights at the transcoder's write carrier, label native-necessity and compare it to circuit-tracer's own predicted drop (agree / invert) under a frozen rule, report error nodes as uncovered, seal an offline-re-derivable verdict table |
| Investigation | Same-parent causal panels with per-arm evidence and errors |
| Instrument Trial (`saturn_pub.trial`) | Arbitrate a standard-instrument reading (patching/probe/cosine/SAE) against native continuation into an agree/invert/inconclusive row with a frozen decision rule |
| Program | Replay measured interventions within explicit recipient/context support |
| ReplayBundle | Seal a measured program, local cut graph, receipts, environment and adapter provenance |
| DependencyGraph | Declared dirty closure and exact instance-local reuse |
| TrainingTransaction | Inspect candidate updates; promote or restore the registered closure |
| Shared tensor store (`saturn_pub.shared_store`) | Immutable tensor files shared by hardlink across stores on one filesystem; the pool is `set_shared_store(root)` if set, else `MDB_SHARED_TENSOR_STORE`, else the nearest `.mdb-storage.json` |
| Metadata-delta route (`saturn_pub.route`) | Payload-free catalog of candidate deltas: select by tag before hydrating any bytes, resolve the chosen delta through a caller-owned content-verified resolver (deduplicated, byte-accounted), then apply, replay vs native, and roll back exactly |

The circuit-tracer interop is exercised as a flagship on real `google/gemma-2-2b` weights with
the Gemma Scope transcoders, against a panel preregistered before the run (56 candidates / 7 task
families; admission = native greedy top-1 equals the target; `top_k = 20`; thresholds frozen).
**50 of 56 prompts admitted**. Steering the graph's top-20 features to −2× flips the native top-1
on **45 of 50** prompts, and zero-ablating them flips **15 of 50** (every multi-hop prompt); a
matched-random set of 20 features flips 20 and 5. On **1000 single-feature edges** native effects
agree with circuit-tracer's own predicted drop **84.6 % of the time (95 % CI 82.4–86.8 %)** with
a single inversion; agreement is near-total on direct-recall families and lowest on compositional
ones (multi-hop 58.1 %, translation 68.6 %). Where the graph's group predictions miss, they
mostly *under*-predict the real model, worst on multi-hop prompts; circuit-tracer's unconstrained
intervention mode is the most accurate and its direct-effects mode the least. Transcoder **error
nodes** carry 11–19 % of node influence the feature circuit never exposes. A first published run
mis-dosed the native interventions (an activation-indexing bug, now fixed and regression-tested)
and its group conclusions were withdrawn; see the correction note in the experiment. Limits: single-GPU, greedy, batch-one, fp32
native vs bf16 replacement; agreement is measured against circuit-tracer's *own* predicted drop,
not ground-truth causal necessity. Every number and CI is in the
[circuit-tracer experiment](https://github.com/JHollenb/saturn-lab/blob/main/experiments/circuit_tracer/README.md) (saturn-lab); the adapter's
block-streamed path reproduces the resident forward **bitwise** on these weights (max logit Δ 0.0,
2.4 GB vs 10.6 GB peak VRAM).

Investigation and Program are small public mechanisms,
not copies of the entire private research workbench. The native downstream consumer remains
the behavioral authority. A failed exploratory score does not erase a measured trend.

## Guides

Start with the [documentation index](docs/README.md) to choose a package and workflow.

### MDB

- [Engine README: `mdb engine` REPL, `mdb serve` and web viewer, state-cell edits, measured numbers](packages/mdb/README.md)
- [Installation](packages/mdb/docs/INSTALL.md)
- The lane-era tool (the `mdb-lanes` plug-in behind `mdb lanes VERB`), its usage guides,
  qualification records and the mdb experiments live in the
  [saturn-lab research repository](https://github.com/JHollenb/saturn-lab/blob/main/README.md).
- [Repository layout and independent builds](docs/monorepo.md)

### Saturn toolkit

Start with [when and how to use each capability](docs/usage.md), then choose a
[runnable example](examples/README.md) or [notebook](notebooks/README.md).

- [Architecture and scope](docs/architecture.md)
- [Debugger](docs/debugging.md)
- [Symbols, provenance, and debugging repair](docs/debug-symbols-paths.md)
- [Experiments and programs](docs/experiments.md)
- [Reversible training](docs/training.md)
- [Write an adapter](docs/adapters.md)
- [SAELens and TransformerLens interop](docs/interop.md)
- [circuit-tracer: arbitrate attribution-graph edges against the native consumer](docs/circuit-tracer.md)
- [FLUX diffusion families and block-streamed residency](docs/diffusion-families.md)
- [Pretrained model recipes](docs/pretrained.md)
- [Build a writer, debug its futures, and replay](docs/writer-demo.md)
- [Instrument Trial: arbitrate a reading against the native consumer](docs/trial.md)
- [Capabilities and numerical contracts](docs/capabilities.md)
- [The metadata-delta route: select a delta before hydrating, apply, roll back](docs/route.md)
- [Release validation](docs/validation.md)
- [Extraction provenance](PROVENANCE.md)

## Development

```bash
pytest -q
ruff check .
python -m build
```

Before changing code, read [CONTRIBUTING.md](CONTRIBUTING.md): layout and what ships, setup, versioning and releases, testing and bit-identity rules, adding a model family, and where to file bugs and feature requests.

Apache 2.0. Model weights and upstream libraries retain their own licenses.
