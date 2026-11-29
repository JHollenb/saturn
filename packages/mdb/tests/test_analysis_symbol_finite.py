"""Binding edits and runs on tiny Qwen2 (bf16) / Qwen3 (fp32), one section per addition.

* key-cell credit closes to the native change at every attention output;
* the indirect parts close to the native consumer change;
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from mdb.analysis import symbol_finite as sf  # noqa: E402
from mdb.analysis import symbols  # noqa: E402
from mdb.analysis.forecast import Logit, Margin, Refusal  # noqa: E402
from mdb.analysis.reads import readout  # noqa: E402
from mdb.core.pointers import check_bounded  # noqa: E402
from mdb.core.records import verify_record  # noqa: E402
from mdb.ops.debugger import open_tiny  # noqa: E402

PROMPT = [1, 5, 9, 3]
M = Margin(3, 4, 9)


@pytest.fixture(scope="module", params=[("qwen2", "bf16"), ("qwen3", "fp32")],
                ids=lambda c: "-".join(c))
def debugger(request):
    return open_tiny(*request.param)


def _native(debugger):
    run = debugger.run(PROMPT)
    run.until("t3.logits")
    return run


def _fp32(run):
    return run.adapter.model.lm_head.weight.dtype == torch.float32


def _bindings(run):
    return symbols.table(run, consumer=M).tensors["binding_objects"]


# --------------------------------------------------------------------------- 1: key-cell credit


def test_credit_closes_at_every_attention_output_and_credits_key_cells(debugger):
    run = _native(debugger)
    reader = readout(run, M)
    donor = debugger.run([2, 7, 9, 3], name="donor")
    donor.until("t3.logits")
    symbols.declare(run, "keys", ["t1.L0.k"])
    rem = 1e-6 if _fp32(run) else 2e-2
    for binding in [symbols.declared(run)["keys"], *_bindings(run)]:
        for source in (None, donor):
            edited = sf.edit_bindings(run, [binding], 3, donor=source)
            found = sf.credit(run, edited, reader, binding)
            edited.close()
            assert found["closure_max"]["value"] < 1e-12            # P07 in float64
            for layer in found["layers"]:
                terms = sum(layer[k]["value"] for k in ("routing", "payload", "interaction"))
                assert terms + layer["remainder"]["value"] == pytest.approx(
                    layer["native"]["value"], abs=1e-12)
                assert abs(layer["remainder"]["value"]) < rem
                assert layer["routing"]["authority"] == "derived-exact"
                assert layer["remainder"]["authority"] == "measured"
            if binding.name == "keys":
                total = found["total"]
                assert total["payload_on_binding"]["value"] == 0.0     # k cells carry nothing
                if source is None:   # a donor key can leave a bf16 p bit-identical
                    assert total["routing_on_binding"]["value"] != 0.0   # zeroed: p moves
                assert total["interaction_on_binding"]["value"] == 0.0


def test_edit_bindings_writes_the_dosed_cell(debugger):
    run = _native(debugger)
    donor = debugger.run([2, 7, 9, 3], name="donor")
    donor.until("t3.logits")
    binding = next(b for b in _bindings(run) if b.name == "t1")
    edited = sf.edit_bindings(run, [binding], 3, dose=0.5, donor=donor)
    for port in ("k", "v"):
        x = run.read_cache(0, port)[0, :, 1].double()
        d = donor.read_cache(0, port)[0, :, 1].double()
        got = edited.read_cache(0, port)[0, :, 1].double()
        assert torch.allclose(got, x + 0.5 * (d - x), atol=1e-6 if _fp32(run) else 2e-2)
    edited.close()
    with pytest.raises(Refusal, match="carries edits"):
        sf.edit_bindings(edited, [binding], 3)


def test_table_adds_finite_without_changing_other_fields(debugger):
    run = _native(debugger)
    plain = symbols.table(run, consumer=M)
    table = symbols.table(run, consumer=M, finite="zero")
    check_bounded(table.report)
    verify_record(table.records[0])
    for old, new in zip(plain.report["bindings"], table.report["bindings"]):
        assert {k: v for k, v in new.items() if k != "finite"} == old
        assert {"edit", "credit", "closure_max", "full"} <= set(new["finite"])
    with pytest.raises(Refusal, match="scalar consumer"):
        symbols.table(run, consumer="t3.L1.h_out", finite="zero")


# --------------------------------------------------------------------------- 2: indirect share


def test_indirect_parts_close_to_the_native_consumer_change(debugger):
    run = _native(debugger)
    reader = readout(run, M)
    lam = sf.adjoints(run, reader)
    assert len(lam) == run.adapter.layers
    for binding in _bindings(run):
        found = sf.split(run, binding, reader, through=lam)
        ind = found["indirect"]
        native = ind["native_delta"]["value"]
        parts = (ind["direct"]["value"] + ind["attention_rest"]["value"]
                 + sum(v["value"] for v in ind["mlp"].values()) + ind["norm"]["value"]
                 + ind["stream_rounding"]["value"] + ind["rounding"]["value"])
        assert parts == pytest.approx(native, abs=1e-12)
        assert abs(ind["closure"]["value"]) < 1e-12
        if native:
            share = 1 - ind["direct"]["value"] / native
            assert ind["indirect_share"]["value"] == pytest.approx(share, abs=1e-12)
        if _fp32(run):
            assert abs(ind["rounding"]["value"]) < 1e-6
            assert abs(ind["mlp"]["mlp_remainder"]["value"]) < 1e-6
        direct = sum(found["credit"]["total"][k]["value"] for k in
                     ("routing_on_binding", "payload_on_binding", "interaction_on_binding"))
        assert ind["direct"]["value"] == pytest.approx(direct, abs=1e-15)
        for layer in ind["layers"]:
            assert layer["swiglu_closure"]["value"] < 1e-12            # P15 in float64
            assert set(layer["through"]) == {"gate", "up", "interaction", "mlp", "attention"}
            assert layer["through"]["mlp"]["authority"] == "derived-local"
    from mdb.analysis.finite import f64, mlp_pullback
    from mdb.analysis.reads import layer_module

    for layer in range(run.adapter.layers):          # the vector form of the P14 pullback
        mlp = layer_module(run.adapter, layer).mlp
        norm = layer_module(run.adapter, layer).post_attention_layernorm
        r = run.read(f"t3.L{layer}.r").double().reshape(-1)
        full = mlp_pullback(lam[layer], r, mlp.gate_proj.weight, mlp.up_proj.weight,
                            mlp.down_proj.weight, norm.weight, norm.variance_epsilon).total
        mine = sf._pullback(run, 3, layer, lam[layer] @ f64(mlp.down_proj.weight),
                            lam[layer])
        rel = float((mine - full).norm() / full.norm())
        assert rel < (1e-5 if _fp32(run) else 5e-2)  # captured g, u vs float64 recomputed
    with pytest.raises(Refusal, match="margin"):
        sf.adjoints(run, readout(run, Logit(3, 4)))
