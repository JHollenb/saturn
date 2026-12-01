# Changelog

All notable changes to `model-runtime` (import `saturn`, `src/saturn`, repository root; named `saturn-pub` / `saturn_pub` before 0.5.0). The version number is set by the owner. Each release is one commit that sets the version in `pyproject.toml` and `src/saturn/__init__.py`, with an annotated tag `saturn-vX.Y.Z` on it (`saturn-pub-vX.Y.Z` before 0.5.0), and from 0.5.0 it is published to PyPI. `model-debugger` (mdb) has its own changelog and `mdb-vX.Y.Z` tags in `packages/mdb/CHANGELOG.md`.

Sections 0.4.3 and earlier were reconstructed from `git log -- pyproject.toml src/saturn_pub/__init__.py` and the commits in each range; they are summaries, not a full audit. Tags for 0.2.0 to 0.4.3 were created afterwards on the commits that first set each version. Earlier history: see `git log`. Entries before 0.5.0 use the names of their time (`saturn-pub`, `saturn_pub`, `mdb-runtime`).

## [Unreleased]

## [0.5.0] — 2026-11-30

The first release on PyPI. It also contains the two sections below it, written before the
version number was set (the research split to saturn-lab, and the llama3 RoPE / debugger fixes).

### Changed (breaking): renamed distribution, import and command

| Before | From 0.5.0 |
| --- | --- |
| distribution `saturn-pub` (Git only) | `model-runtime` on PyPI |
| import `saturn_pub` | `saturn` |
| command `saturn-pub` | `saturn` |
| mdb's distribution `mdb-runtime` | `model-debugger` (0.4.0), which requires `model-runtime>=0.5.0,<0.6` |

There is no compatibility package: `import saturn_pub` fails after the upgrade.

Unchanged: every serialized identity. Schema and format ids keep their `saturn-pub-` prefix
(`saturn-pub-receipt-v1`, `saturn-pub-statecut-v2`, `saturn-pub-local-cut-v2`,
`saturn-pub-tensor-v1`, the adapter state schemas, ...), so stores, cuts, receipts, replay
bundles and fingerprints written by 0.4.x load and verify unchanged: a tiny Qwen2 cut saved by
0.4.4 loads, verifies and restores under 0.5.0 with the same cut fingerprint and model identity,
and a fresh capture of the same state has the same fingerprint.

What does change: an Act's `implementation_digest` / `implementation_state_digest` include the
module that defines its operation (code identity, which was already specific to the Python
version). The builtin operations (`Act.zero`, `Act.add`, `Act.replace`) now live in
`saturn.core`, so a receipt for one of them has different operation digests, and so a different
receipt fingerprint, than the same act under 0.4.x. Old receipts still verify as sealed
documents, but a measured panel saved under 0.4.x no longer matches the acts of 0.5.0, so
`Program.compile` refuses it: re-measure the panel. Operations defined in your own modules are
unaffected. A replay bundle whose factory module is a `saturn_pub.*` module cannot be loaded
(the module is imported by name).

The wheel and sdist carry `LICENSE` and `NOTICE`, and the metadata has project URLs.

Migration:

```sh
pip uninstall saturn-pub mdb-runtime
pip install "model-debugger[autoregressive]"     # or: pip install "model-runtime[ar]"
```

- `import saturn_pub` → `import saturn` (and every `saturn_pub.x` → `saturn.x`, including
  `python -m saturn_pub.cli` → `python -m saturn.cli`).
- The `saturn-pub` command → `saturn` (`saturn debug`, `saturn inspect`, `saturn route`).
- `mdb-runtime[...]` → `model-debugger[...]` in requirements; `saturn-pub` → `model-runtime`.

## [0.5.0] (continued) — research split to saturn-lab

Part of 0.5.0. Research code moved out of this repository into
saturn-lab (a research repository, not a supported library) after `682dd16`; everything
below is still in this repository's history at that commit. Serialized identities (schema names,
fingerprints, the `saturn_pub_citation` key) are unchanged in the moved code.

### Changed (breaking): removed public imports and where they went

| Removed from `saturn_pub` | Now |
| --- | --- |
| `saturn_pub.evidence` (`bisect`, `claims`, `xref`, `citations`, `_canonical`, `cli`; `ClaimsRegistry`, `first_divergence_pairs`, `make_cuts`, `make_citation`, `verify`, ...) | `saturn_lab.evidence` |
| `saturn_pub.certificate` (`gate`, `workload`, `panel`, `register`; `InductionCircuitPolicy`, `certify_induction_route`, `ConsumerContract`, `InductionPanelSpec`, `register_certificate_claim`, `certificate_receipt`, ...) | `saturn_lab.certificate` |
| `saturn_pub.experimental` (`memory.SharedQwenMemory`, `memory.SharedQwenAdapter`, `phase.PhaseLaw`, `phase.PhaseOriginAdapter`, `phase.relocated_scores`, `phase.rotate_pairs`, ...) | `saturn_lab.experimental` |
| `saturn_pub.trial.verify_bundle`, `NECESSITY_THRESHOLD`, `COSINE_RECOVERED_THRESHOLD`, `saturn_pub.trial.main`, and the packaged `saturn_pub/trial_data/` bundle | `saturn_lab.trial` (with `trial_data/`) |
| console script `saturn-pub-trial-verify` | `saturn-lab-trial-verify` |
| CLI subcommand `saturn-pub evidence {bisect,claims,xref,cite}` | `saturn-lab-evidence {bisect,claims,xref,cite}` |

`saturn_pub.trial` keeps the arbitration API (`Reading`, `DecisionRule`, `TrialRow`, `arbitrate`,
`grade`, `Trap`, `traps`, `TRAPS`), which `saturn_pub.interop.circuit_tracer` uses.
`examples/instrument_trial.py` no longer runs the bundle verifier and its report has no
`bundle_verifier` key.

### Removed (repository, not the wheel)

- `experiments/` (family validation, diffusion family validation, LM block residency, the
  circuit-tracer flagship, the FLUX.2 writer recipe and the rest): saturn-lab `experiments/`.
- `examples/evidence_bisect.py`, `examples/induction_certificate.py`, `examples/shared_memory.py`,
  `notebooks/03_runtime_memory.ipynb`, `docs/evidence.md`, `docs/certificate.md`,
  `docs/related-experiments.md`, and the moved subpackages' tests: saturn-lab.
- Job ids and owner-host paths were dropped from the README and docs; the measured numbers are
  unchanged.

## [0.5.0] (continued) — other changes

- Added: the llama adapter accepts `rope_type: "llama3"` (Llama-3.x scaled RoPE). The native
  `rotary_emb` already builds that `inv_freq`, so the stepped rotation is the native one. Every
  other scaled type (linear, dynamic, yarn, longrope, ...) and `llama3` on any other family are
  still refused under the same named rule. The refusal message now names the `rope_type`.
  Measured on real weights: Llama-3.2-1B row in the README's supported-models table.
- Fixed: `saturn-pub` debugger `info steps` failed unpacking `_cut_state` (it returns three
  values since `0126b10f`).
- Docs: the README's gemma2 real-weight row cited 3.8e-5, which no result file holds; it now
  cites the circuit-tracer run's adapter validation (1.6e-5, fp32 CPU). The Qwen3-8B residency
  row said the model does not fit resident; no resident run was attempted (the result file's
  `fits_resident` compares weight bytes to card memory only), and the README and
  docs/validation.md now say that.

## [0.4.4] — 2026-11-28

- Public `DecoderAdapter.native_cache`, `run_layer` and `apply_logit_softcap` (delegate to the private `_cache`, `_run_layer`, `_apply_logit_softcap`, which stay), so mdb's `consumer_gradient` no longer reaches into private methods. mdb pins `saturn-pub>=0.4.4`.

## [0.4.3] — 2026-11-17

Tag `saturn-pub-v0.4.3` (901422e).

- Public `cut_blocks`, `Blocks` and `StateCut.from_blocks`, so mdb checkpoints can store and rehydrate a native cut without saturn-pub internals. mdb pins `saturn-pub>=0.4.3`.

## [0.4.2] — 2026-11-16

Tag `saturn-pub-v0.4.2` (5493dd3). mdb pins `>=0.4.2`.

- `set_shared_store(root)`: an explicit shared pool for the store.
- Optional side-stream prefetch and host embedding for streamed residency; tiny modules stay out of the streamed prefetch chain.
- Stepping speedups with unchanged fingerprints, and audit fixes to them.
- One copy, one hash and one validation per call in the core and decoder adapter; mixing in float64.
- Read-only probe, port controllers and tensor blobs.

## [0.4.1] — 2026-10-28

Tag `saturn-pub-v0.4.1` (ddb6617).

- Qualified symbols joined to branch-bound dataflow slices and findings (`saturn_pub.symbols`).
- Execution reused by mdb and persisted investigations; MDB state tools and Jacobian workspace published on top of the public runtime.
- circuit-tracer interop reads selected activations through `active_features`; streamed Qwen `create_causal_mask` made robust across transformers versions.

## [0.4.0] — 2026-10-02

Tag `saturn-pub-v0.4.0` (79e7a11).

- Block-streamed residency for the decoder language-model adapters, with offline streamed==resident tests.
- Native Gemma-2 decoder adapter (soft-cap, sliding window, GeGLU) and a version-robust embedding scale.
- The metadata-delta route: select a measured delta before hydrating.
- `saturn_pub.certificate`: fail-closed induction-circuit certificate.
- circuit-tracer interop (`saturn_pub.interop.circuit_tracer`): native edge test, graph-vs-native agreement, group interventions, precomputed selection and carrier-path cap.

## [0.3.0] — 2026-10-02

Tag `saturn-pub-v0.3.0` (465e1ae).

- `saturn_pub.trial`: offline verifier and consumer-gated arbitration; redacted, re-pinned Instrument Trial receipt bundle.
- Stdlib-only evidence subpackage wired into the CLI, with offline evidence-plane tests.

## [0.2.0] — 2026-09-30

Tag `saturn-pub-v0.2.0` (f00e149). Initial public release of saturn-pub. Earlier history: see `git log`.
