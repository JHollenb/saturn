# Releases and installing one

mdb (distribution `model-debugger`) and the Saturn runtime it runs on (distribution
`model-runtime`, import `saturn`) are released from the
[saturn repository](https://github.com/JHollenb/saturn) and published on PyPI: `model-debugger`
from 0.4.0, `model-runtime` from 0.5.0. Every PyPI release also has a Git tag on the commit it was
built from.

## Installing a release

```sh
pip install "model-debugger[autoregressive]"          # newest release; brings model-runtime
pip install "model-debugger[autoregressive]==0.4.0"   # one release
mdb version                                           # 0.4.0
```

`model-debugger` pins a range of `model-runtime` versions (`model-runtime>=0.5.0,<0.6` for 0.4.0;
see `dependencies` in `packages/mdb/pyproject.toml` of the ref), so pip resolves a matching
Saturn by itself. The extras are listed in [INSTALL.md](INSTALL.md#extras).

Releases before 0.4.0 (`mdb-v0.3.1` and older) were not on PyPI; their tags build the old
distribution names `mdb-runtime` and `saturn-pub` and install from Git as their own docs say.

## Which ref to use from Git

| Ref | What it is | Use it for |
|---|---|---|
| tag `mdb-vX.Y.Z` (latest: `mdb-v0.4.0`) | the commit an mdb release was built from; never moves | reproducing a release from source |
| tag `saturn-vX.Y.Z` (latest: `saturn-v0.5.0`) | the commit a `model-runtime` release was built from; never moves | the same, for Saturn |
| branch `release/mdb-X.Y` (now `release/mdb-0.4`) | that minor series: its newest patch release, plus any docs or help fixes not released yet; moves when a fix lands | staying on a series and taking its fixes |
| branch `main` | development; version `X.Y.Z.devN` | changes not released yet; may break |

From a clone, check out the ref and install both directories:

```sh
git clone https://github.com/JHollenb/saturn && cd saturn
git checkout mdb-v0.4.0          # or main for development
pip install . "./packages/mdb[autoregressive]"
```

The `model-runtime` at the same ref is always inside the range `model-debugger` pins. Saturn's
tags before 0.5.0 are named `saturn-pub-vX.Y.Z` (its distribution's old name).

## How releases are made

- **main is development.** Every change lands on `main` first. Its version is the next release
  with a `.dev0` suffix (`0.4.1.dev0` after 0.4.0), in `packages/mdb/pyproject.toml`
  and `mdb.__version__`. `CHANGELOG.md` collects changes under `[Unreleased]`.
- **One release branch per minor version**, `release/mdb-X.Y`, started from a release commit on
  `main`. Users who want a stable series follow it.
- **Fixes are cherry-picked.** A fix for a released series is committed on `main`, then
  cherry-picked onto `release/mdb-X.Y` with `git cherry-pick -x` (the commit names its `main`
  original). New features and changes of behaviour stay on `main` until the owner cuts the next
  release from it. The owner sets every version number; before 1.0 a release cut from `main` may
  be a patch or a new minor series with its own `release/mdb-X.Y` branch.
- **A minor release** (`X.Y.0`) is cut from `main`: one release commit on `main` sets the version
  to `X.Y.0` in both places and renames `[Unreleased]` to `## [X.Y.0] — DATE` (a new empty
  `[Unreleased]` above it). `release/mdb-X.Y` is created at that commit and the tag `mdb-vX.Y.0`
  goes on it; the next commit on `main` sets `X.Y.1.dev0`. Patch releases of the series are then
  made on the branch as below.
- **A patch release** is one commit on the release branch that sets the version in both places and
  adds a `## [X.Y.Z] — DATE` section to `CHANGELOG.md`; `main`'s changelog notes it too.
- **Tags** are annotated, named `mdb-vX.Y.Z`, on the release commit (for a patch release, on the
  release branch). Only tagged commits are releases: docs or help fixes cherry-picked onto a release
  branch after its last tag ship with its next tag. A tag is never moved or reused.
- **Saturn** (`model-runtime`) has its own version (`pyproject.toml` at the repository root,
  `saturn.__version__` in `src/saturn/__init__.py`), its own changelog (`CHANGELOG.md` at the
  repository root) and its own tags `saturn-vX.Y.Z`. When an mdb change needs a Saturn change,
  Saturn's version is raised and mdb's `model-runtime` lower bound is raised in the same commit, so
  that one ref always installs a matching pair; for a released series both are cherry-picked.
  Publish `model-runtime` before the `model-debugger` that needs it.

## Building and publishing

Build from a clean checkout of the tagged commit. PyPI versions are immutable: a published file
can never be replaced, only yanked, so check before uploading.

```sh
# 1. the web viewer goes into the mdb wheel (gitignored; hatch packs only files that exist)
(cd packages/mdb/web && npm ci && npm run build)    # writes packages/mdb/src/mdb/serve/static

# 2. sdists and wheels
uv build --out-dir dist/model-runtime               # from the repository root
uv build packages/mdb --out-dir dist/model-debugger

# 3. checks: metadata and README rendering, package isolation, contents
uvx twine check dist/model-runtime/* dist/model-debugger/*
python scripts/check_package_isolation.py --saturn-dist dist/model-runtime --mdb-dist dist/model-debugger
unzip -l dist/model-runtime/*.whl; unzip -l dist/model-debugger/*.whl
```

The wheels must hold only `saturn/` and `mdb/` (with `mdb/serve/static/`) plus `LICENSE` and
`NOTICE` in their `.dist-info`; no tests, `__pycache__` or `saturn_pub`.

4. Install both wheels into a fresh virtual environment outside the checkout (`model-runtime`
   first, then `model-debugger[autoregressive]`) and run the README examples, `saturn --help`,
   `mdb --help` and `mdb version`.
5. Upload `model-runtime` first, then `model-debugger`: `uvx twine upload dist/model-runtime/*`,
   then the same for `dist/model-debugger/*`. The dependencies must all be on PyPI: a Git or URL
   dependency (`name @ git+...`) is refused at upload, which is why mrun-pub is not an extra.
6. Push the tags (`saturn-vX.Y.Z`, `mdb-vX.Y.Z`) and the release branch.
