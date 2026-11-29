"""``help`` lists the slots that are not built yet with their text, plainly."""

import io

from mdb.ops import Context, registry
from mdb.repl.shell import Shell


def test_help_prints_each_unbuilt_slots_text_plainly():
    shell = Shell(Context(None), out=io.StringIO())
    shell.execute("help")
    lines = [l for l in shell.out.getvalue().splitlines() if l.startswith("not built yet:")]
    slots = {n: o.milestone for n, o in registry().items() if o.milestone is not None}
    if not slots:     # every slot is built: help prints no such line
        assert lines == []
        return
    assert all(f"{name}: {text}" in lines[0] for name, text in slots.items())
    assert not any(f"{name}(" in lines[0] for name in slots)


def test_help_why_and_a_typed_why_point_at_the_verbs_that_exist():
    shell = Shell(Context(None), out=io.StringIO())
    shell.execute("help why")
    shell.execute("why")
    out = shell.out.getvalue()
    assert out.count("there is no `why` verb") == 2
    for verb in ("explain M[a,b]", "backtrace", "reads SOURCE --consumer C", "circuit C"):
        assert verb in out and verb.split()[0] in registry()
    shell.execute("frobnicate")
    assert 'undefined command "frobnicate"; try "help"' in shell.out.getvalue()
