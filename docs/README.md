# Saturn documentation

This repository ships two independent Python packages. Both wrap native model
execution with inspectable state, branches, interventions and replay. Choose the
package whose workflow and numerical contract fit the job.

| Package | Starting point | Best fit |
| --- | --- | --- |
| `saturn-pub` / `saturn_pub` | [Capability usage guide](usage.md) | Local causal experiments, interpretability integrations and reversible training |
| `mdb-runtime` / `mdb` | [Engine README](../packages/mdb/README.md) | A port-level debugger for decoder models (`mdb engine`, `mdb serve`, web viewer) |

See [two packages, one repository](monorepo.md) for installation, builds, separate
test suites and migration details. Installing one package does not install the other.

Changing the code: [CONTRIBUTING.md](../CONTRIBUTING.md) (repository rules: versioning, testing, adding a model family, issues and feature requests).

## MDB

- [Package README: the port-level engine (`mdb engine`, `mdb serve`, web viewer)](../packages/mdb/README.md)
- [Installation and optional dependencies](../packages/mdb/docs/INSTALL.md)
- [Releases: tags, release branches and installing a release](../packages/mdb/docs/RELEASING.md)
- The lane-era tool (the `mdb-lanes` plug-in), its usage, backend, symbol-table and
  qualification guides, the native-circuit design notes and the mdb experiments moved to the
  [saturn-lab research repository](https://github.com/JHollenb/saturn-lab/blob/main/README.md) (`docs/`, `experiments/`, `results/`).

The detailed MDB guides live with its package so its source distribution retains
its documentation. The links above are the repository-wide entry points.

## Saturn toolkit

- [Choose a capability by job](usage.md), [runnable examples](../examples/README.md) and [notebooks](../notebooks/README.md)
- [Architecture](architecture.md), [capabilities and numerical contracts](capabilities.md), [runtime and memory scope](runtime-memory-scope.md)
- [Debugger](debugging.md) and [symbols, provenance and debugging repair](debug-symbols-paths.md)
- [Experiments and measured programs](experiments.md) and [reversible training](training.md)
- [Adapters](adapters.md), [pretrained recipes](pretrained.md) and [diffusion families](diffusion-families.md)
- [SAELens / TransformerLens](interop.md) and [circuit-tracer](circuit-tracer.md) integrations
- [Writer demonstration](writer-demo.md) and [Instrument Trial](trial.md)
- [Metadata-delta route](route.md)
- [Release validation](validation.md) and [extraction provenance](../PROVENANCE.md)
