"""Novelty stage (``mdb.analysis.measure.novelty``): a bridge-coded cell is novel, an input copy is
not, a shortcut whose input names the bridge is never novel, and the walk stops at the first
pass."""

import pytest

torch = pytest.importorskip("torch")

from mdb.analysis.measure import novelty as nv  # noqa: E402

BRIDGES = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
FAMILY = ["f", "g", "h", "f", "g", "h", "f", "g", "h"]   # every bridge once per family


def _codes(scale_bridge, scale_item, seed=0):
    g = torch.Generator().manual_seed(seed)
    centre = {b: torch.randn(16, generator=g) for b in "ABC"}
    return [scale_bridge * centre[b] + scale_item * torch.randn(16, generator=g) for b in BRIDGES]


def test_share_bridge_code_near_one_and_item_code_near_zero():
    bridge = [r["share"] for r in nv.bridge_share(_codes(1.0, 0.05), BRIDGES, FAMILY)]
    item = [r["share"] for r in nv.bridge_share(_codes(0.0, 1.0), BRIDGES, FAMILY)]
    assert min(bridge) > 0.95
    assert abs(sum(item) / len(item)) < 0.35


def test_share_exact_values():
    vals = [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([3.0])]
    rows = nv.bridge_share(vals, ["A", "A", "B"], ["f", "f", "f"])
    # item 0: same-bridge sq dist 1, different-bridge 9 -> 1 - 1/9
    assert rows[0]["share"] == pytest.approx(1 - 1 / 9)
    assert rows[2]["share"] is None and rows[2]["reason"] == "no same-bridge partner"


def test_family_held_fixed_in_denominator():
    # the different-bridge partner of another family is not used
    vals = [torch.tensor([0.0]), torch.tensor([1.0]), torch.tensor([100.0])]
    rows = nv.bridge_share(vals, ["A", "A", "B"], ["f", "f", "g"])
    assert rows[0]["share"] is None
    assert rows[0]["reason"] == "no different-bridge item in the family"


def test_novel_vs_input_reencoding_vs_no_code():
    cell = _codes(1.0, 0.05)
    plain_input = _codes(0.0, 1.0, seed=3)              # descriptors unrelated to the bridge
    named_input = _codes(1.0, 0.0, seed=4)              # the input names the bridge (shortcut)
    v = nv.novelty(cell, plain_input, BRIDGES, FAMILY)
    assert all(r["verdict"] == nv.NOVEL for r in v)
    s = nv.novelty(cell, named_input, BRIDGES, FAMILY)
    assert all(r["share_ref"] == pytest.approx(1.0) for r in s)
    assert all(r["verdict"] == nv.INPUT for r in s)
    c = nv.novelty(_codes(0.0, 1.0, seed=5), plain_input, BRIDGES, FAMILY)
    assert all(r["verdict"] in (nv.NO_CODE, nv.INPUT) for r in c)
    assert sum(r["verdict"] == nv.NO_CODE for r in c) >= 7


def test_answer_clause_reported_when_not_separable():
    answer = [b.lower() for b in BRIDGES]                  # one-to-one with the bridge
    assert not nv.answer_separable(BRIDGES, answer)
    r = nv.novelty(_codes(1.0, 0.05), _codes(0.0, 1.0, seed=3), BRIDGES, FAMILY, answer=answer)
    assert r[0]["answer_clause"].startswith("not decidable")
    assert r[0]["verdict"] == nv.NOVEL


def test_answer_clause_applied_when_separable():
    answer = ["x", "x", "x", "x", "x", "x", "y", "y", "y"]  # A and B share an answer
    assert nv.answer_separable(BRIDGES, answer)
    # a cell coding the answer, not the bridge: A and B items carry the same value
    g = torch.Generator().manual_seed(1)
    cx, cy = torch.randn(16, generator=g), torch.randn(16, generator=g)
    cell = [(cx if a == "x" else cy) + 0.01 * torch.randn(16, generator=g) for a in answer]
    r = nv.novelty(cell, _codes(0.0, 1.0, seed=3), BRIDGES, FAMILY, answer=answer)
    assert all(x["verdict"] in ("answer re-encoding", nv.NO_CODE) for x in r)


def test_missing_cells_undecidable():
    vals = _codes(1.0, 0.05)
    vals[0] = None
    r = nv.novelty(vals, _codes(0.0, 1.0, seed=3), BRIDGES, FAMILY)
    assert r[0]["verdict"] == nv.UNDECIDABLE
    assert r[1]["verdict"] == nv.NOVEL


def test_permutation_null_centres_near_zero():
    null = nv.permutation_null(_codes(1.0, 0.05), BRIDGES, FAMILY, n=50, seed=1)
    assert null["n"] == 50 and null["p05"] <= null["median"] <= null["p95"]
    assert null["median"] < 0.5


def test_walk_back_first_pass_in_order():
    graph = {"F": ["a", "b"], "a": ["c"], "b": ["d"], "c": [], "d": []}
    ok = {"b", "c", "d"}
    w = nv.walk_back("F", lambda n: graph[n], lambda n: n in ok)
    assert w["found"] and w["node"] == "b" and w["step"] == 1
    assert [v[0] for v in w["visited"]] == ["F", "a", "b"]
    w0 = nv.walk_back("F", lambda n: graph[n], lambda n: n == "F")
    assert w0["node"] == "F" and w0["step"] == 0
    none = nv.walk_back("F", lambda n: graph[n], lambda n: False)
    assert not none["found"] and len(none["visited"]) == 5
