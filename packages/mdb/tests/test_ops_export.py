"""``export NAME to=DIR``: a durable checkpoint and the records that reference it as one directory
another project imports (``start from=DIR``), round trip on tiny Qwen2 fp32."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import mdb  # noqa: E402
from mdb.core import index  # noqa: E402
from mdb.core.errors import Refused  # noqa: E402
from mdb.engine.models import tiny_model  # noqa: E402
from mdb.ops import dispatch  # noqa: E402

TOKENS = [1, 5, 9, 3]


def test_export_bundle_round_trip_into_another_project(tmp_path):
    first = mdb.attach(tiny_model("qwen2", "fp32"), project=tmp_path / "a")
    run = first.run(TOKENS, prefill=0)
    run.until("t1.L1.sg")
    run.set("t1.L1.u", torch.full(run.port_shape("u"), 0.125), "add")
    run.until("t2.L0.h")
    ctx = first.ops(run)
    dispatch(ctx, "checkpoint", {"name": "pre"})
    where, cut = run.where, run.checkpoint()["cut"]
    dispatch(ctx, "start", {"prompt": [1, 7, 9, 3], "name": "clean", "prefill": 0})
    dispatch(ctx, "until", {"target": "t3.logits"})
    dispatch(ctx, "start", {"from": "pre", "name": "resumed"})
    swept = dispatch(ctx, "sweep", {"port": "h", "origin": "clean", "consumer": "t3.M[4,9]",
                                    "rows": "2:4"})       # a stored record about the resumed run
    dispatch(ctx, "until", {"target": "t3.logits"})
    sealed = ctx.run.read("t3.logits").clone()

    out = dispatch(ctx, "export", {"name": "pre", "to": str(tmp_path / "bundle")})
    assert out["checkpoint"] and out["recipe"] and out["records"] == [swept["stored"]]
    sid = first.session_id
    for rid in out["records"]:
        assert out["state"] in str(index.get_record(first.project, sid, rid))
    with pytest.raises(Refused, match="not empty"):
        dispatch(ctx, "export", {"name": "pre", "to": str(tmp_path / "bundle")})
    with pytest.raises(Refused, match="no checkpoint named"):
        dispatch(ctx, "export", {"name": "nope", "to": str(tmp_path / "other")})

    # another project, a fresh debugger: start from the bundle directory
    second = mdb.attach(tiny_model("qwen2", "fp32"), project=tmp_path / "b")
    later = second.ops(None)
    started = dispatch(later, "start", {"from": str(tmp_path / "bundle"), "verify": "true"})
    assert started["where"] == where and started["verified"]["ok"]
    assert later.run.checkpoint()["cut"] == cut
    assert [edit["port"] for edit in later.run.committed_edits()] == ["u"]
    dispatch(later, "until", {"target": "t3.logits"})
    assert torch.equal(later.run.read("t3.logits"), sealed)

    # imported: the name, the records and restart work in project b; importing again is a no-op
    assert dispatch(later, "checkpoints", {})["checkpoints"][0]["name"] == "pre"
    assert dispatch(later, "start", {"from": "pre"})["where"] == where
    assert dispatch(later, "restart", {"name": "pre"})["where"] == where
    for rid in out["records"]:
        assert index.get_record(second.project, sid, rid)["id"] == rid
    assert second.import_bundle(tmp_path / "bundle")["id"] == out["state"]
