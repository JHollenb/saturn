"""``path=true`` on ``compare`` and ``sweep`` and ``whatif ADDR donors=NAMES`` in the REPL
(requests ``mdb-verdict-path-diverged`` and ``mdb-donors-whatif-cache-cells``).

Tiny Qwen2 bf16, clean ``1 7 9 3 6 2`` and corrupt ``1 5 9 3 6 2``, ``prefill=0``. Each new column
equals the library call it wraps (``paths.paired``, ``donors.whatif``, ``donors.whatif_cells``);
the session is unchanged; without the new options the results carry no new keys.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_ops_predict import unlabelled  # noqa: E402

import mdb  # noqa: E402
from mdb.analysis.measure import donors, paths  # noqa: E402
from mdb.analysis.predict.consumers import Margin  # noqa: E402
from mdb.engine.models import tiny_model  # noqa: E402
from mdb.ops import BadArgs, Refused, dispatch  # noqa: E402
from mdb.ops.lines import parse  # noqa: E402
from mdb.ops.predict import session_digest  # noqa: E402
from mdb.repl.render import render  # noqa: E402

CLEAN, CORRUPT, OTHER = [1, 7, 9, 3, 6, 2], [1, 5, 9, 3, 6, 2], [1, 8, 9, 3, 6, 2]
CONSUMER = "t5.M[4,9]"


@pytest.fixture(scope="module")
def tiny():
    return mdb.attach(tiny_model("qwen2", "bf16"))


def _ctx(tiny, at="t5.logits"):
    ctx = tiny.ops()
    for name, tokens in (("clean", CLEAN), ("d-other", OTHER), ("d-self", CORRUPT)):
        dispatch(ctx, "start", {"prompt": tokens, "name": name, "prefill": 0})
        dispatch(ctx, "until", {"target": at})
    dispatch(ctx, "start", {"prompt": CORRUPT, "prefill": 0})
    dispatch(ctx, "until", {"target": at})
    return ctx


def test_sweep_path_columns_equal_paired_per_cell(tiny):
    ctx = _ctx(tiny)
    before = session_digest(ctx)
    args = {"port": "h", "origin": "clean", "consumer": CONSUMER, "rows": "1:3"}
    plain = dispatch(ctx, "sweep", args)
    assert "path" not in plain and "path_diverged" not in plain["table"]
    out = dispatch(ctx, "sweep", {**args, "path": True})
    assert unlabelled(out) == [] and session_digest(ctx) == before
    table = out["table"]
    assert table["delta"] == plain["table"]["delta"]
    moved = 0
    for i, layer in enumerate(table["layers"]):
        for j, row in enumerate(table["rows"]):
            address = f"t{row}.L{layer}.h"
            ref = paths.paired(ctx.run, [(address, tiny.runs["clean"].read(address), "replace",
                                          None)], Margin(5, 4, 9))
            assert table["path_diverged"][i][j] == ref["path"]["diverged"]
            assert table["frozen_delta"]["value"][i][j] == ref["frozen"]["dM"]["value"]
            assert ref["total"]["dM"]["value"] == pytest.approx(table["delta"]["value"][i][j],
                                                                abs=1e-6)
            moved += ref["path"]["diverged"]
    assert out["path"]["diverged"]["value"] == moved
    assert any("path-diverged:" in line for line in render(out).splitlines())
    assert parse("sweep", "h rows=1:3 = clean --consumer t5.M[4,9] path=true")["path"] is True
    with pytest.raises(Refused, match="one origin"):
        dispatch(ctx, "sweep", {**args, "origin": "clean,d-other", "path": True})


def test_compare_path_per_side(tiny):
    ctx = _ctx(tiny)
    before = session_digest(ctx)
    a, b = "t1.L0.h=0.5 add", "t2.L1.v=0.25 add"
    plain = dispatch(ctx, "compare", {"a": a, "b": b, "consumer": CONSUMER})
    assert "path" not in plain
    out = dispatch(ctx, "compare", {"a": a, "b": b, "consumer": CONSUMER, "path": True})
    assert unlabelled(out) == [] and session_digest(ctx) == before
    assert set(out["path"]) == {"A", "B", "A+B"}
    ref = paths.paired(ctx.run, [("t1.L0.h", 0.5, "add", None)], Margin(5, 4, 9))
    assert out["path"]["A"]["frozen"] == ref["frozen"]["dM"]
    assert out["path"]["A"]["path"]["diverged"] == ref["path"]["diverged"]
    for name in ("A", "B", "A+B"):
        assert out["path"]["A" if name == "A" else name]["total"]["value"] == pytest.approx(
            out["effects"][name]["value"], abs=1e-6)
    assert sum(line.startswith("  path ") for line in render(out).splitlines()) == 3
    assert parse("compare", f"{a} {b} --consumer {CONSUMER} path=true")["path"] is True
    dispatch(ctx, "checkpoint", {"name": "here"})
    mixed = dispatch(ctx, "compare", {"a": "here", "b": b, "consumer": CONSUMER, "path": True})
    assert mixed["path"]["A"]["state"] == "absent" and "verdict" in mixed["path"]["B"]


def test_whatif_donors_port_pattern_and_cache_cell(tiny):
    ctx = _ctx(tiny)
    before = session_digest(ctx)
    out = dispatch(ctx, "whatif", {"target": "t1.L0.h", "donors": "clean,d-*",
                                   "consumer": CONSUMER})
    assert out["donors"] == ["clean", "d-other", "d-self"] and out["n_donors"]["value"] == 3
    assert unlabelled(out) == [] and session_digest(ctx) == before
    for entry in out["per_donor"]:
        one = dispatch(ctx, "whatif", {"target": "t1.L0.h", "value": f"{entry['name']}:t1.L0.h",
                                       "consumer": CONSUMER})
        assert entry["delta"] == one["measured"]["delta"]
    self_patch = out["per_donor"][2]
    assert self_patch["informative"] is False and self_patch["verdict"] == "no effect"
    text = render(out)
    assert "donors 3" in text and "d-self" in text
    with_path = dispatch(ctx, "whatif", {"target": "t1.L0.h", "donors": "clean",
                                         "consumer": CONSUMER, "path": True})
    assert "path" in with_path["per_donor"][0] and "n_path_diverged" in with_path
    assert unlabelled(with_path) == []

    # a cache cell: the run at the consumer row's first stop (donors.whatif_cells)
    cells = _ctx(tiny, at="t5.L0.h")
    address = "cache.L1.v[kv0,row=1]"
    got = dispatch(cells, "whatif", {"target": address, "donors": "clean,d-other,d-self",
                                     "consumer": CONSUMER})
    ref = donors.whatif_cells(cells.run, address, [tiny.runs[n] for n in
                                                   ("clean", "d-other", "d-self")],
                              Margin(5, 4, 9))
    assert [d["margin"]["value"] for d in got["per_donor"]] == [d["margin"] for d in
                                                                 ref["per_donor"]]
    assert got["n_informative"]["value"] == 2 and got["per_donor"][2]["informative"] is False
    assert unlabelled(got) == []
    assert parse("whatif", f"{address} donors=clean,d-* --consumer {CONSUMER}") == {
        "target": address, "donors": "clean,d-*", "consumer": CONSUMER}
    with pytest.raises(BadArgs):
        dispatch(ctx, "whatif", {"target": "t1.L0.h", "value": 1.0, "donors": "clean",
                                 "consumer": CONSUMER})
    with pytest.raises(Refused, match="no run"):
        dispatch(ctx, "whatif", {"target": "t1.L0.h", "donors": "nope-*", "consumer": CONSUMER})
