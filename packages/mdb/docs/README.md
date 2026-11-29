# mdb documentation

The main reference is the package [README](../README.md): install, hello world, addresses, ports,
verbs, predictions, verdicts, prompt sets, the web viewer and known limits. These pages go deeper
on one subject each.

| Page | What it covers |
|---|---|
| [REAL-MODEL-CPU.md](REAL-MODEL-CPU.md) | A first session on a small real model (Qwen3-0.6B) on a laptop CPU: the answer's logits, `explain`, `whatif`, a clean/corrupt `sweep`, with measured time and memory. |
| [CONFIG.md](CONFIG.md) | Config files (`~/.config/mdb/config.toml`, `<project>/mdb.toml`) and `MDB_*` variables: precedence, every key, what a config file may not set and why, `mdb config show/explain/init/check`, the provenance block in records. |
| [INSTALL.md](INSTALL.md) | Installing from the saturn-pub repository, the extras, checking the install, building the web app and the wheel, the separate lanes plug-in. |
| [BRANCHES-POOLS-HOLDS.md](BRANCHES-POOLS-HOLDS.md) | `Run.set` with selectors and cross-run values, holds, `Branches`, `Pool`, checkpoints (core files), transcoders, custody and record sinks, multi-site feature watches. |
| [INTEROP.md](INTEROP.md) | `mdb.interop`: one name table for mdb, TransformerLens and nnsight; importing their values; batched nnsight edits; re-measuring another tool's claim natively; circuit-tracer graphs. |
| [SAE-WORKED-EXAMPLE.md](SAE-WORKED-EXAMPLE.md) | Using a residual SAE suite with mdb: `sae load`, `features`, `feature`, error splicing, feature edits, unit matching, a variable census (numbers measured on a real model). |
| [SYMBOL-TABLE-SCHEMA.md](SYMBOL-TABLE-SCHEMA.md) | Column reference of the symbol table (`symbols`), its frame export and JSON schema, and the bindings of `mdb.machines.x86`. |
| [CHECKPOINT-SCHEMA.md](CHECKPOINT-SCHEMA.md) | Field reference and JSON Schemas of a checkpoint (state document `mdb-checkpoint-v2`, `checkpoint-state` record body), part addressing, and what loading and `Checkpoint.run` check and refuse. |
| [PROOF-IDS.md](PROOF-IDS.md) | What the `P01` to `P33` tags in mdb's output mean. |
| [PERFORMANCE.md](PERFORMANCE.md) | What is fast since 0.2.1 (measured), `lookahead="auto"`, the cost of foreign hooks, and the known remaining costs with planned fixes. |
| [RECORDS.md](RECORDS.md) | The record format (schema v3): stored form, ids, column claims, bounds, plug-in sinks (`mdb.sinks`), checkpoint-state and machine records, reading v2 records and `mdb records migrate`. |
| [RELEASING.md](RELEASING.md) | Release tags (`mdb-vX.Y.Z`) and branches (`release/mdb-X.Y`), installing a release with pip from Git, how minor and patch releases are made. |

Runnable examples are in [../examples](../examples/README.md); start with `00-hello-tiny`.

To change mdb, read the repository's [CONTRIBUTING.md](https://github.com/JHollenb/saturn-pub/blob/main/CONTRIBUTING.md).
