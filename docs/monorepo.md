# Two packages, one repository

The repository root builds `model-runtime`, imported as `saturn`. The second
package lives at `packages/mdb`, builds `model-debugger`, and is imported as `mdb`.
Each has its own `pyproject.toml`, source tree, tests, examples and documentation.
MDB may depend on and import the public `saturn` package through declared
package requirements. The dependency direction is `mdb -> saturn`; the
Saturn core remains independent of MDB. MDB declares `model-runtime>=0.5.0,<0.6`
and retains its existing state and numerical contracts. The new public-session
adapter delegates execution to Saturn; see the public-session projects document in the saturn-lab research repository (not published).
The [documentation index](README.md) covers both packages; start with the
[MDB overview](../packages/mdb/README.md) or [Saturn capability guide](usage.md).

## Choose and install a package

From the repository root:

```sh
python -m pip install '.[ar,diffusion,train]'
python -m pip install './packages/mdb[autoregressive]'
```

MDB installs the Saturn metadata/execution core as a dependency. To use the
local versions together, install `pip install . ./packages/mdb`. Both bare cores
remain usable without model frameworks.
Saturn model extras use public dependencies. MDB's scheduler and diffusion extras
pin a public mrun-pub Git revision over HTTPS;
see [MDB installation](../packages/mdb/docs/INSTALL.md).
Use separate environments when reproducing their qualified model runs: MDB pins
Torch 2.13.0, while Saturn's current development lock pins Torch 2.14.0.

MDB commands documented relative to its checkout should run from `packages/mdb`:

```sh
cd packages/mdb
python -m pip install '.[autoregressive,dev]'
python -m pytest -q tests/test_engine_run.py      # the test files of the module you touch
python examples/00-hello-tiny/hello_tiny.py
```

Saturn's existing root installation, examples, notebooks and `uv.lock` keep their
original paths. MDB is deliberately not a member of the root uv workspace: its
private extras and qualification pins must not affect Saturn dependency resolution.

## Build and validate

With the `build` tool installed, from the repository root:

```sh
python -m pytest -q
python -m build --outdir dist/saturn
python -m build packages/mdb --outdir packages/mdb/dist
python scripts/check_package_isolation.py
```

Run MDB's tests in its own process/environment. Its test import guard permits
public `saturn` imports and rejects the common workspace imports (the private
research runtime shares the top-level name `saturn` since 0.5.0, so it is not blocked by name); collecting both suites together
would defeat their isolation and can cause test-module name collisions.
CI runs the suites separately on Python 3.10 and 3.12, then checks the built
distributions and bare installed imports. Saturn linting excludes the MDB tree;
MDB retains its own configuration and qualified source bytes.

Public MDB CI runs the autoregressive and dependency-free mechanics without
private Git access. Image execution and worker payload staging tests explicitly
skip when their optional mrun dependency is absent. The full integration suite
requires the dependencies from MDB's installation guide; a public mechanics pass
does not qualify that private integration or a deployed scheduler.

The isolation check verifies both wheels and source distributions, installs the
two bare wheels into a fresh environment outside the checkout, and checks each
API with model frameworks and private workspace packages forbidden. MDB may
import the installed Saturn package; Saturn is checked with MDB forbidden
to preserve the one-way dependency. Saturn distributions exclude the MDB package;
MDB wheels contain only MDB runtime code and declare any Saturn dependency
instead of bundling its source.

## Migration and compatibility

MDB's original history through `70f2b33` was imported without squashing using a
Git subtree at `packages/mdb`. Its current uncommitted research-session and paper
adapter work was copied into that package before relocation. Runtime module bytes,
serialized schema names, checkpoint identities and extraction provenance remain
unchanged by the move. Existing qualification receipts remain historical evidence
for their recorded sources; relocation does not certify a new model/backend lane.

After `682dd16` the research trees (`packages/mdb-lanes`, `packages/mdb-experiments`, the root
`experiments/`) and the research subpackages of `saturn` (`evidence`, `certificate`,
`experimental`, the Instrument Trial bundle verifier) moved to the separate
saturn-lab repository (not published); they remain in this repository's
history at that commit.

Maintainer extraction tools (now in saturn-lab `tools/`) that consume the private Saturn research
checkout require an explicit `--upstream /path/to/saturn`. Do not rerun extraction as part
of ordinary installation or overwrite adapted runtime modules casually.

Shared contracts and cross-package backends are permitted. Prefer direct reuse
of public Saturn APIs over copied implementations or a separate bridge solely
for package isolation. Declare dependencies, reconcile model-library pins, and
test installed-package integration before relying on a shared execution path.
Co-location does not make existing cuts interchangeable or qualify deployed
fleet debugger attachment.
