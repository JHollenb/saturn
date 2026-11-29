"""``mdb``: the engine's command line; lane commands come from the ``mdb-lanes`` plug-in.

Engine verbs (implemented in this distribution):

    mdb engine MODEL [PROMPT]     port-level REPL (``python -m mdb.repl``); MODEL is a checkpoint
                                  directory, a locally cached model name, tiny:qwen2, or the
                                  http:// address of a running ``mdb serve`` (remote session)
    mdb serve --project DIR [--tiny qwen2|qwen3|llama|mistral | --model PATH|NAME] [--port N]
              [--allow-host H ...] [--allow-remote]    web viewer of a recorded project (``mdb.serve``); with --tiny
                                  or --model it also holds a live debugger the web app steps
    mdb config show|explain KEY|init|check
                                  the resolved settings and where each came from (mdb.toml,
                                  ~/.config/mdb/config.toml, MDB_* variables; docs/CONFIG.md)
    mdb records migrate PATH      write the schema-v3 twin of a JSONL record file (new file +
                                  id map; never in place); ``mdb records verify PATH`` checks one
    mdb lanes [VERB ...]          list, or run, a verb of the lanes plug-in
    mdb version

Every other verb (``open``, ``run``, ``attach``, ``project``, ``capabilities``, ``bench``, ``vm``,
...) is provided by the plug-in through the ``mdb.lanes`` entry-point group. ``mdb lanes VERB``
runs it; a bare ``mdb VERB`` runs it too, after a one-line notice on stderr. Without the plug-in
such a verb exits with status 2 and says so; any other word is an unknown verb.

Importing this module loads no model framework, no numpy, no web framework and no lane module.
"""
import sys

from .core.settings import TINY_FAMILIES  # the one list; stdlib only

ENGINE_VERBS = ("engine", "serve", "config", "records", "lanes", "version")
USAGE = ("usage: mdb {engine,serve,config,records,lanes,version} ...  |  mdb lanes VERB ...\n"
         "  engine   port-level model REPL: mdb engine MODEL [PROMPT] [--project DIR]\n"
         f"           MODEL = checkpoint directory | cached model name |\n"
         f"           tiny:{'|'.join(TINY_FAMILIES)} |\n"
         "           http://HOST:PORT of a running mdb serve (mdb engine --help)\n"
         "  serve    web viewer: mdb serve --project DIR [--port N]; live debugger with\n"
         f"           --tiny {'|'.join(TINY_FAMILIES)} | --model PATH|NAME (mdb serve --help);\n"
         "           --project may be left out when a config file sets [project] dir\n"
         "  config   settings: mdb config show | explain KEY | init [--project DIR] | check\n"
         "  records  record files: mdb records migrate PATH (v2 -> v3, new files) |\n"
         "           mdb records verify PATH\n"
         "  lanes    commands of the mdb-lanes plug-in (mdb lanes lists them)\n"
         "  version  print the engine version")


def _no_plugin(verb):
    what = "has no commands" if verb == "lanes" else f"cannot run {verb!r}, which is not an engine verb"
    print(f"mdb lanes {what}: the mdb-lanes plug-in is not installed (no 'mdb.lanes' entry points "
          "found; it lives in the saturn-lab research repository). Engine verbs: "
          + ", ".join(ENGINE_VERBS) + ".", file=sys.stderr)
    return 2


def _lanes(argv, *, notice):
    from .core import plugins

    verb = argv[0]
    run = plugins.verb(verb)
    if run is None:
        if not plugins.installed() and verb in plugins.LANES_VERBS:
            return _no_plugin(verb)
        if not plugins.installed():
            print(f"mdb: unknown verb {verb!r}; verbs: {', '.join(ENGINE_VERBS)} (mdb --help)",
                  file=sys.stderr)
            return 2
        print(f"mdb: unknown verb {verb!r}; engine verbs: {', '.join(ENGINE_VERBS)}; "
              f"lanes verbs: {', '.join(plugins.verbs())}", file=sys.stderr)
        return 2
    if notice:
        print(f"mdb: {verb!r} is a lanes command (mdb-lanes plug-in); running it as "
              f"'mdb lanes {verb}'", file=sys.stderr)
    return run(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print(USAGE)
        return 0
    verb = argv[0]
    if verb == "engine":
        from .repl.__main__ import main as engine_main
        return engine_main(argv[1:])
    if verb == "serve":
        from .serve.__main__ import main as serve_main  # fastapi loads only when it runs
        return serve_main(argv[1:])
    if verb == "config":
        from .repl.config import main as config_main
        return config_main(argv[1:])
    if verb == "records":
        from .core.migrate import main as records_main
        return records_main(argv[1:])
    if verb == "version":
        from . import __version__
        print(__version__)
        return 0
    if verb == "lanes":
        if len(argv) == 1:
            from .core import plugins
            if not plugins.installed():
                return _no_plugin("lanes")
            print("\n".join(plugins.verbs()))
            return 0
        return _lanes(argv[1:], notice=False)
    return _lanes(argv, notice=True)
