"""``mdb.sinks`` entry points: an installed package receives every sealed record, once, where the
file sink does (``custody.emit``), only while ``records.plugins`` / ``MDB_RECORDS_PLUGINS`` names
it. A fake distribution (a ``*.dist-info`` directory on ``sys.path``) declares the sinks."""

import sys
import textwrap
import warnings

import pytest

from mdb.core import custody, plugins, settings
from mdb.core.records import migrate_record, seal_record, verify_record

IDENTITY = {"family": "qwen2", "parameters_sha256": "0" * 64}

SINKS = '''
GOT = {"good": [], "other": [], "closed": [], "files": []}

class Good:
    def write(self, record):
        GOT["good"].append(record)

    def close(self):
        GOT["closed"].append("good")

    def file(self, record, path):
        GOT["files"].append((record["id"], record["kind"], path))

class Other:
    def write(self, record):
        GOT["other"].append(record["id"])

class Bad:
    def write(self, record):
        raise OSError("tracker down")

class Mutate:
    def write(self, record):
        record["body"]["schema"] = "changed"
        record["id"] = "0" * 64

def Broken():
    raise ImportError("no tracker library")
'''


def _seal(n=1):
    return seal_record(session_id="s", kind="supplied-forecast", model_identity=IDENTITY,
                       execution={"device": "cpu"}, authority="supplied",
                       body={"schema": "x", "target": {"row": n}, "edit": {},
                             "supplied": {"value": 1.0, "authority": "supplied"},
                             "library": {"name": "t"}, "address_map": {},
                             "sealed_at": {"where": "t1.logits"}})


@pytest.fixture()
def fake(tmp_path, monkeypatch):
    """The fake distribution on ``sys.path``; returns its ``GOT`` (imported only when loaded)."""
    dist = tmp_path / "fake_sinks-0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: fake-sinks\nVersion: 0.1\n")
    (dist / "entry_points.txt").write_text(textwrap.dedent("""\
        [mdb.sinks]
        good = fake_sinks:Good
        other = fake_sinks:Other
        bad = fake_sinks:Bad
        mutate = fake_sinks:Mutate
        broken = fake_sinks:Broken
        """))
    (tmp_path / "fake_sinks.py").write_text(SINKS)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("fake_sinks", None)
    plugins.clear()
    custody.clear()
    custody.reread()
    custody._PLUGINS.clear()
    custody._PLUGIN_WARNED.clear()
    for sink in custody.sinks():
        sink.close()
    yield lambda: sys.modules["fake_sinks"].GOT
    for sink in custody.sinks():
        sink.close()
    custody._PLUGINS.clear()
    custody._PLUGIN_WARNED.clear()
    sys.modules.pop("fake_sinks", None)
    plugins.clear()


def _enable(monkeypatch, value):
    monkeypatch.setenv("MDB_RECORDS_PLUGINS", value)
    custody.reread()


def test_installed_alone_receives_nothing_and_nothing_is_looked_up(fake, monkeypatch):
    def refuse(group):
        raise AssertionError(f"entry points read with plugins off ({group})")

    with monkeypatch.context() as patched:
        patched.setattr(plugins, "entries", refuse)
        _seal()
        assert custody.plugin_sinks() == []
    assert "fake_sinks" not in sys.modules


def test_each_sealed_record_reaches_the_plugin_exactly_once_like_the_file_sink(
        fake, monkeypatch, tmp_path):
    _enable(monkeypatch, "good")
    path = tmp_path / "records.jsonl"
    with custody.records_to(path) as sink:
        sealed = [_seal(n) for n in range(3)]
        migrate_record(sealed[0])                     # no sink receives a migrated record
    got = fake()["good"]
    assert [r["id"] for r in got] == [r["id"] for r in sealed]
    assert [r["id"] for r in sink.records()] == [r["id"] for r in sealed]
    assert got == sealed and got[0] is not sealed[0]  # the logical record, as a copy
    assert fake()["other"] == []                      # installed, not named
    custody._close_plugins()
    assert fake()["closed"] == ["good"]


def test_all_enables_every_installed_sink_and_failures_warn_once(fake, monkeypatch):
    _enable(monkeypatch, "all")
    with pytest.warns(RuntimeWarning) as caught:
        first = _seal(1)
        second = _seal(2)
    text = sorted(str(w.message) for w in caught)
    assert len(text) == 2                             # bad (write) and broken (load): once each
    assert "'bad' failed to write a record: OSError: tracker down" in text[0]
    assert "'broken' failed to load: ImportError" in text[1]
    assert fake()["other"] == [first["id"], second["id"]]
    assert [r["id"] for r in fake()["good"]] == [first["id"], second["id"]]
    verify_record(first)                              # "mutate" changed only its own copy
    assert first["body"]["schema"] == "x"


def test_a_name_that_is_not_installed_warns_and_sealing_goes_on(fake, monkeypatch):
    _enable(monkeypatch, "missing, good")
    with pytest.warns(RuntimeWarning, match="'missing' is not installed"):
        record = _seal()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _seal(2)                                       # warned once only
    assert fake()["good"][0]["id"] == record["id"]


def test_a_project_file_may_not_enable_plugins(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "mdb.toml").write_text('[records]\nplugins = ["good"]\n')
    with pytest.raises(settings.ConfigError, match="records.plugins: a project file may not"):
        settings.resolve(env={}, cwd=tmp_path)


def test_a_checkpoint_file_is_announced_once_it_is_written(fake, monkeypatch, tmp_path):
    from mdb.engine import checkpoint
    from mdb.ops.debugger import open_tiny

    _enable(monkeypatch, "all")                       # Other has no file(): skipped
    run = open_tiny("qwen3", "fp32").run([1, 2, 3, 4], name="r")
    path = tmp_path / "cut.pt"
    record = checkpoint.save(run, path)
    assert fake()["files"] == [(record["id"], "checkpoint-state", str(path))]
    assert path.exists() and record["id"] in [r["id"] for r in fake()["good"]]
