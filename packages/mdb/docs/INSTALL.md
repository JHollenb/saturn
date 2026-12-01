# Installing mdb

## Install

mdb (`model-debugger`, import name `mdb`) depends on `model-runtime` (import name `saturn`,
`>=0.5.0,<0.6`). Both are available on PyPI, `model-debugger` from 0.4.0 and `model-runtime`
from 0.5.0:

```sh
pip install "model-debugger[autoregressive]"     # brings model-runtime with it
```

Before 0.4.0 the distribution was `mdb-runtime` and Saturn's was `saturn-pub`, neither on PyPI;
remove an old install first (`pip uninstall saturn-pub mdb-runtime`).

Both live in the [saturn repository](https://github.com/JHollenb/saturn); to edit the code or
follow `main` (the development branch), install them together from a checkout:

```sh
git clone https://github.com/JHollenb/saturn
cd saturn
pip install . "./packages/mdb[autoregressive]"
# or, to edit the code:
pip install -e . -e "./packages/mdb[autoregressive]"
```

`git checkout mdb-vX.Y.Z` before installing gives a released version. Tags `mdb-v0.3.1` and older
build the old distribution names (`saturn-pub`, `mdb-runtime`). Tags, branches and how fixes
reach a release: [RELEASING.md](RELEASING.md).

Python 3.10 or newer. mdb never searches for a source checkout at run time: it imports only
installed packages.

## Extras

| Extra | Adds | Needed for |
|---|---|---|
| (none) | `model-runtime` only, no model framework | `mdb version`, `mdb serve` of a recorded project (with `serve`), reading records |
| `autoregressive` | torch 2.13.0, numpy, safetensors, transformers 5.14.1, accelerate 1.14.0 | `mdb engine`, `mdb.open_tiny`, `mdb.attach`, `mdb.trace`: anything that runs a model |
| `serve` | fastapi, uvicorn, pydantic, websockets, numpy | `mdb serve` (web viewer and live sessions) |
| `s3` | boto3 | an `s3://` checkpoint store (`[storage] checkpoint_store`, [CONFIG.md](CONFIG.md)) |
| `interop` | transformer-lens 4.4.0, nnsight 0.8.2 | `mdb.interop` (TransformerLens and nnsight names, imports, batched edits) |
| `transformerlens` | `autoregressive` plus transformer-lens 4.2.0 | an older pinned TransformerLens environment |
| `discovery` | torch, numpy, safetensors | framework-light analysis without transformers |
| `diffusion`, `all` | torch, transformers, accelerate, diffusers, pillow | the diffusion pipelines of the lanes plug-in |
| `dev` | pytest, ruff, hatchling | running the tests and building |

The `mrun` extra of 0.3.x (and mrun-pub inside `diffusion` / `all`) is gone: it was a Git
dependency, which PyPI does not accept. To submit jobs to an mrun scheduler, install the client
yourself: `pip install "mrun-pub @ git+https://github.com/JHollenb/mrun-pub"`.

The examples need further libraries (SAELens, pyvene, matplotlib); the table in
[examples/README.md](../examples/README.md) lists them.

## Check the install

```sh
mdb version                                   # 0.4.0 from PyPI or the tag; X.Y.Z.devN on main
mdb engine tiny:qwen2 --tokens "1 5 9 3"      # a REPL on a random tiny model, CPU, no download
python examples/00-hello-tiny/hello_tiny.py   # from packages/mdb: the debugger loop in ~60 lines
```

`mdb engine MODEL` takes a checkpoint directory, the name of a model in the local Hugging Face
cache, `tiny:qwen2|qwen3|llama|mistral`, or the address of a running `mdb serve`. Nothing is ever
downloaded. A real model needs eager attention (`attn_implementation="eager"`, which `mdb engine`
sets when it loads a checkpoint) and runs on CPU or CUDA. On Apple MPS `whatif` fails (no float64).

## Configuration (optional)

mdb runs with no config file. To keep defaults (dtype, device, model locations, project, record sink, REPL init file) out of every command line, write a commented template and edit it:

```sh
mdb config init      # ~/.config/mdb/config.toml (or $XDG_CONFIG_HOME/mdb/config.toml)
mdb config show      # the resolved settings and where each came from
```

A project can carry its own `mdb.toml`. On Python 3.10 the TOML reader is `tomli`, which is installed as a dependency. See [CONFIG.md](CONFIG.md).

## The web viewer

`mdb serve` needs the `serve` extra (`pip install "model-debugger[autoregressive,serve]"`). The
wheel on PyPI carries the built browser app. **A pip install from Git or from a checkout has no
browser app** unless it was built first: the app is built from `web/` with npm and is not checked
in, so `mdb serve` prints `web build absent` when it starts and answers `GET /` with 404
`web_build_absent`. The JSON API at `/api/v1` works without it. To get the viewer from a checkout,
build it (Node.js and npm needed) and install from that checkout:

```sh
cd saturn/packages/mdb/web
npm ci && npm run build          # writes packages/mdb/src/mdb/serve/static
cd ../../..
pip install . "./packages/mdb[autoregressive,serve]"
```

An editable install (`pip install -e`) sees the build with no reinstall, and a wheel built after
`npm run build` carries it.

## Tests and building

From `packages/mdb`, with the `dev` and `autoregressive` extras:

```sh
python -m pytest -q tests/test_engine_run.py     # run the test files of the module you touch
uv build --out-dir dist                          # sdist + wheel; build the web app first
```

The test suite uses only random tiny CPU models. The serve tests need `fastapi` and `httpx` and are
skipped without them. To test an installed wheel, install it into a fresh environment, copy
`tests/` and `examples/` outside the checkout, and run Python with `-I` and no `PYTHONPATH`.

## Lanes plug-in

The commands of the older `mdb` tool (`mdb debug`, `mdb doctor`, `mdb help`, `mdb capabilities`,
`mdb verify`, ...) are not part of this package. They come from the separate `mdb-lanes`
plug-in (`packages/mdb-lanes` in the saturn-lab research repository, which is not published), which registers
them through the `mdb.lanes` entry-point group:

The plug-in is not published, so there is no install command for it. Once it is installed, `mdb lanes` lists its verbs and `mdb lanes VERB` runs one.

Without the plug-in, `mdb lanes` prints "mdb lanes has no commands: the mdb-lanes plug-in is not
installed" and exits with status 2; a bare `mdb debug` exits 2 with "mdb lanes cannot run
'debug', which is not an engine verb: the mdb-lanes plug-in is not installed". A word that is
neither an engine verb nor a verb of the plug-in is reported as an unknown verb. The plug-in's own
documentation lives in saturn-lab, not in this package.
