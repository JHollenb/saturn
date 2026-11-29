# Saturn toolkit: runtime and memory scope

The `saturn_pub` package contains small executable foundations from these
investigations. Names below describe its concrete mechanisms and boundaries.
The same repository also contains [MDB](../packages/mdb/README.md), whose
[managed branch memory and durable backing](https://github.com/JHollenb/saturn-lab/blob/main/docs/USAGE.md#memory-and-addresses)
have separate runtime and numerical contracts.

The [usage guide](usage.md) explains which mechanics are automatic, which APIs must
be chosen explicitly, and provides runnable examples for each capability.

| Area | Included and runnable in `saturn_pub` | Outside this package |
|---|---|---|
| Runtime execution | Adapter transitions, typed state addresses, declared Acts, model/execution identity checks | Arbitrary model lowering and a production permission service |
| Change authority | Isolated preview, parent-bound commit, abort, exact restore, immutable receipts | Remote admission and deployment services |
| Branching building blocks | Nested forks, replay, retained cuts, named branch heads, durable local ancestry; [usage](usage.md#alternative-model-continuations) | Automated branch-search orchestration |
| Measured programs | `Program`: measured ordered Acts bound to an exact recipient parent and context | Learned address registry, general temporal compiler, measured-program atlases |
| Partial evaluation | `DependencyGraph`: declared dependencies, versioned implementations, dirty closure | Full private virtual machine and arbitrary program execution |
| Model debugger | Typed execution points/surfaces, boundary breakpoints, branch-local value watches, trace/diff/replay, intervention, commit/restore, save/load | Remote attach and Python-source breakpoints |
| Evidence map | Source/address/writer/carrier/consumer graph with separate divergence, repair, collateral and native-consumer rows | Automatic causal discovery or semantic verdicts |

Runtime authority lives in the Session; these modules do not introduce a second
neural executor. Read copies and declared write addresses make changes explicit.
Callable Acts and adapters remain trusted Python code, not an OS security sandbox.

The experimental shared-KV-memory and phase-transport references (`SharedQwenMemory`,
`SharedQwenAdapter`, `PhaseLaw`, `PhaseOriginAdapter`) that earlier releases shipped as
`saturn_pub.experimental` moved to the saturn-lab research repository (`saturn_lab.experimental`),
together with their example and notebook.

## Hands-on entry points

- [AR debugger notebook](../notebooks/01_debugger.ipynb): stop after a layer, inspect KV,
  fork native/candidate futures, intervene, commit, restore, and replay in a fresh process.
- [Diffusion debugger notebook](../notebooks/02_diffusion_debugger.ipynb): stop at a
  denoising step, branch a latent, compare numerical futures, and save/load a cut.
- saturn-lab [full writer experiment](https://github.com/JHollenb/saturn-lab/blob/main/experiments/flux2_writer/README.md): pretrained recipient
  images, construction provenance, rejected futures, exact rollback, and replay.

The tiny notebooks use random native models on CPU without downloads. They demonstrate
execution and memory mechanics. Their token IDs and tiny latents have no trained semantic
meaning. The writer experiment supplies the separate pretrained consumer demonstration.
