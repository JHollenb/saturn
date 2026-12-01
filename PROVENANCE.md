# Extraction provenance

Since 0.5.0 the package is distributed as `model-runtime` and imported as `saturn`; the
`saturn_pub/...` paths below are now `src/saturn/...` (same files, renamed directory). The
sections below are kept as written.

This repository is an independent curated toolkit, not an export of the research tree.
Public contracts are intentionally smaller; private experiment code, result archives, indexes,
model weights, credentials, host configuration, and Git history are excluded.

The implementation was informed by the Saturn research working tree on 2026-09-29,
whose latest committed base was `7dcccb311ef54e65acd60c70b88415f7fdd50229`.
Uncommitted working-tree sources were included in the review; the commit alone is not their identity.

## Direct adaptation

`training/_checkpoint.py` adapts the author's private training checkpoint controller.
Source SHA-256: `6302204520f4f139ff55db6e401601f301c859479435a273ee672713d9fd9e0b`.
The original controller is already family-neutral internally. Public changes rename schema IDs,
remove a workspace-specific comment, and make the all-score-source policy requirement opt-in.
All score views remain recorded; users choose which objectives control continuation.
The registered-mutable-state wrapper is new.
The corresponding original mechanics tests were adapted to the public import namespace.

This retains tested handling of optimizer topology, tied tensors, gradients, nonpersistent buffers,
module modes, RNG, evaluation isolation, state drift, rollback, and immutable decision receipts.

`trial.py` adapts the author's private *Instrument Trial*: a preregistered head-to-head between
standard interpretability instruments and consumer-gated certification. The public `arbitrate` /
`Reading` / `DecisionRule` / `TrialRow` surface, the `Trap` checklist, and the external-reader seam
were written for this repository against the source's documented discipline; they do not vendor the
private arms, graders, or scheduler harness. The offline receipt verifier (`verify_bundle`) and its
redacted, re-pinned receipt bundle moved to the saturn-lab research repository with their
provenance.

The induction-circuit certificate (`certificate/`) and the evidence plane (`evidence/`) that earlier
releases adapted from private modules also moved to saturn-lab; their provenance moved with them.

`saturn_pub/route.py` adapts the concept and payload-free discipline of the author's private
metadata-plus-delta route, which in the research tree was scoped to one diffusion family and built
on a diffusion-specific route register. Source SHA-256 of the adapted files:

- `src/saturn/metadata_delta_route.py`: `6d7cbecc6bde27885c15dd2fd84391bd53f74a4431a9dd0ef3a97e584a5827c1`.
- `src/saturn/temporal_route_register.py`: `edae9d9dcd28e4d9e44a868ef5d26d3ba92198965876253e6b67a80e9c47e611`.

What is kept is the genuinely new mechanism: a tensor-free, content-addressed catalog of candidate
deltas that is queried (`select`) before any heavy state is hydrated, a caller-owned resolver seam
with deduplicated, content-verified, byte-accounted hydration, and a custody receipt that embeds no
payloads. The public version is a thin, adapter-neutral layer over this repository's existing
`Session`/`Act`/`Receipt`: a `DeltaCard` binds a measured builtin operation to a recipient cut and
references its delta bytes by sha256 + shape + dtype; `apply_delta` composes the existing fork /
apply / continue / compare / restore lifecycle into one route-execution receipt whose
`rollback.verified_exact` is the public analog of the private demonstrated exact rollback. Public
changes rename the schema IDs to the `saturn-pub-*` family; drop the diffusion-only register builder
(`build_route_register_from_family_delta_report`) and the private route coordinate, contract,
knowledge-bundle, and codename vocabulary; generalize the selection coordinate to free-form tags so
the same card drives a decoder (`hidden`) and a FLUX block suffix (`image`/`text`); and verify
resolved bytes by exact content address rather than shape/dtype alone. No private register, report,
object-store client, or result archive is vendored; the module imports no torch to build or query a
route.

## Independent small implementations

Core transactions, native adapters, local storage, debugger, investigations, measured programs,
and dependency reuse were written for this repository. They draw on the author's documented state-transaction, causal-panel, measured-program, runtime,
branch-search, partial-evaluation, and phase-transport contracts without copying experiment harnesses.

The shared-memory and modular phase references written for earlier releases moved to saturn-lab.
Optional upstream frameworks are installed separately and keep their own licenses.

The adapter-owned block-streamed residency (`adapters/_residency.py`, originally written for this
repository's FLUX adapters) was extended here to the decoder, Qwen, and Mamba LM adapters so a
model larger than the device can be stepped one native block at a time. This reuses `torch.func`
and the model's own forward and masking; it does not vendor the private paged key/value engine or
any scheduler, which remain outside this repository.


The native Gemma-2 decoder adapter and `saturn_pub/interop/circuit_tracer.py` (the attribution-graph native edge
test) were written for this repository. The edge test reuses circuit-tracer's node-influence algorithm
(`normalize_matrix` + truncated Neumann series), reimplemented so the module imports no `circuit_tracer`; it does
not vendor any circuit-tracer code. The graph-side predicted drops compared against the native effect were
produced by calling circuit-tracer's own `ReplacementModel.feature_intervention` in the private runner (not in
this package). `circuit_tracer` is an optional, lazily imported dependency. The real-weight
validation ran the attribution graph in a dedicated circuit-tracer environment (transformers 4.57.3 + nnsight)
and the native edge test through `saturn_pub` on the same public `google/gemma-2-2b` weights (an ungated mirror
aliased to that name) with the Gemma Scope transcoders; the private runner and scheduler harness are not part of
this package, and the committed results are scrubbed of host, path, and scheduler provenance (job ids are kept).

All bundled owned code is Apache 2.0. No historical scientific result is granted by source extraction.
