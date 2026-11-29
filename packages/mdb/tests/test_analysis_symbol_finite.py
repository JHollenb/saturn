"""Binding edits and runs on tiny Qwen2 (bf16) / Qwen3 (fp32), one section per addition.

* key-cell credit closes to the native change at every attention output;
* the indirect parts close to the native consumer change;
* the decision envelope reproduces cmachine's retained translation fixture (a winner
  quarter-spaced probes miss);
* Moebius terms invert to the measured joint edits;
* the ledger equals the table's mass row by row;
* interface rows give a witness exactly when equal arguments meet different results.
"""

import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from mdb.analysis.measure.readout import readout  # noqa: E402
from mdb.analysis.predict.consumers import Logit, Margin, Refusal  # noqa: E402
from mdb.analysis.symbols import binding as _binding  # noqa: E402
from mdb.analysis.symbols import symbol_finite as sf  # noqa: E402
from mdb.analysis.symbols import symbol_runs as sr  # noqa: E402
from mdb.analysis.symbols import table as symbols  # noqa: E402
from mdb.core.pointers import check_bounded  # noqa: E402
from mdb.core.records import nums_values, verify_record  # noqa: E402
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
    _binding.declare(run, "keys", ["t1.L0.k"])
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
    from mdb.analysis.measure.readout import layer_module
    from mdb.analysis.numerics.finite import mlp_pullback
    from mdb.analysis.numerics.labels import f64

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


# --------------------------------------------------------------------------- 4: interactions


def test_moebius_terms_invert_to_the_measured_joint_edits(debugger):
    run = _native(debugger)
    reader = readout(run, M)
    rows = {b.name: b for b in _bindings(run)}
    found = sf.interactions(run, [rows["t0"], rows["t1"], rows["t2"]], reader)
    assert found["runs"] == 7                                        # {} + 3 singles + 3 pairs
    assert found["inverse_gap"]["value"] < 1e-12
    assert found["floor"]["value"] == 0.0                            # the null edit is the run
    f = {k: v["value"] for k, v in found["outcomes"].items()}
    for pair in found["pairs"]:
        a, b = pair["pair"]
        hand = f[f"{a}+{b}"] - f[a] - f[b] + f["none"]
        assert pair["interaction"]["value"] == pytest.approx(hand, abs=1e-12)
        assert pair["acts"] in ("jointly", "separately")
    with pytest.raises(Refusal, match="2..12"):
        sf.interactions(run, [rows["t0"]] * 13, reader)
    with pytest.raises(Refusal, match="2..12"):
        sf.interactions(run, [rows["t0"]], reader)


def test_table_adds_interactions(debugger):
    run = _native(debugger)
    table = symbols.table(run, consumer=M, interactions=["t1", "t2"])
    verify_record(table.records[0])
    assert table.report["interactions"]["bindings"] == ["t1", "t2"]
    assert table.report["interactions"]["runs"] == 4
    with pytest.raises(Refusal, match="no binding"):
        symbols.table(run, consumer=M, interactions=["t1", "nope"])


# --------------------------------------------------------------------------- 3: doses


FIXTURE = {"lines": [{"token_id": 220, "intercept": 39.05930130026209,
                      "slope": -8.940445101123268},
                     {"token_id": 650, "intercept": 38.48291824576094,
                      "slope": -1.2740947328682815},
                     {"token_id": 6236, "intercept": 35.52944136028461,
                      "slope": 12.076538554331787}]}
CMACHINE = Path("/Users/user/domains/cmachine/tests/fixtures/translation-envelope.json")


def _winner(rows, dose):
    scores = [(Fraction(r["intercept"]) + dose * Fraction(r["slope"]), r["token_id"])
              for r in rows]
    best = max(s for s, _ in scores)
    return sorted(i for s, i in scores if s == best)


class _Lines(sr.DoseProbe):
    """A model-free probe: the supplied lines are the readout, ``measure`` their winner."""

    def __init__(self, rows):
        super().__init__(None, lambda d: {"value": 0.0, "winner": _winner(rows, Fraction(d))[0]})
        self.rows = rows

    def envelope(self, tokens=None):
        return sr.decision_envelope(self.rows)


def test_envelope_reproduces_the_translation_fixture_quarter_probes_miss():
    if CMACHINE.is_file():
        assert json.loads(CMACHINE.read_text())["lines"] == FIXTURE["lines"]
    rows = FIXTURE["lines"]
    report = sr.decision_envelope(rows)
    assert report["coverage"] == "provided-lines-only"
    middle = report["segments"][1]
    assert middle["winner"] == 650
    assert middle["left"] == "324474813684256/4315771582720603"
    assert middle["right"] == "207832459388728/939467298396787"
    assert middle["probe"]["binary64_dose"] == 0.125
    grid = sr.sweep(_Lines(rows), sr.GridDoses(4))
    assert 650 not in grid["winners"] and grid["runs"] == 5
    found = sr.sweep(_Lines(rows), sr.EnvelopeDoses())
    assert 650 in found["winners"] and found["runs"] == 3           # endpoints + one probe
    assert all(p["agrees"] for p in found["points"])
    assert sr.sweep(_Lines(rows))["policy"]["name"] == "envelope"    # the default


def test_envelope_ties_and_random_hulls_against_full_competition():
    rows = [{"token_id": i, "intercept": 0, "slope": s} for i, s in [(9, -1), (0, 0), (8, 1)]]
    report = sr.decision_envelope(rows, -1, 1)
    assert [s["winner"] for s in report["segments"]] == [9, 8]
    assert next(p for p in report["points"] if p["dose"] == "0")["tied_token_ids"] == [0, 8, 9]
    rng = random.Random(239)
    for _ in range(30):
        rows = [{"token_id": i, "intercept": rng.randint(-20, 20), "slope": rng.randint(-10, 10)}
                for i in range(24)]
        found = sr.decision_envelope(rows, -2, 3, vocabulary_size=24)
        for seg in found["segments"]:
            left, right = Fraction(seg["left"]), Fraction(seg["right"])
            assert _winner(rows, (left + right) / 2) == seg["tied_line_ids"]
            assert left < Fraction(seg["probe"]["binary64_dose"]) < right
        for point in found["points"]:
            assert _winner(rows, Fraction(point["dose"])) == point["tied_token_ids"]
    with pytest.raises(ValueError):
        sr.decision_envelope(rows[:1], vocabulary_size=2)


class _Thirds(sr.DosePolicy):
    name = "thirds"

    def doses(self, probe):
        return [probe.lower, 1 / 3, 2 / 3, probe.upper]


def test_liveness_doses_and_a_user_policy_on_a_tiny_model(debugger):
    run = _native(debugger)
    reader = readout(run, M)
    table = symbols.table(run, consumer=M, causal=True)
    check_bounded(table.report)
    verify_record(table.records[0])
    for view in table.report["bindings"]:
        doses = view["causal"]["doses"]
        assert doses["policy"]["name"] == "envelope"
        one = next(p for p in doses["points"] if p["dose"]["value"] == 1.0)
        assert one["delta"]["value"] == view["causal"]["delta"]["value"]   # the same arm
        assert doses["runs"] >= 2
        if _fp32(run):
            assert all(p["agrees"] for p in doses["points"] if p["dose"]["value"] in (0, 1))
    binding = next(b for b in _bindings(run) if b.name == "t2")
    mine = sr.dose_sweep(run, binding, reader, policy=_Thirds())
    assert [p["dose"]["value"] for p in mine["points"]] == [0.0, 1 / 3, 2 / 3, 1.0]
    edited = sf.edit_bindings(run, [binding], 3, dose=1 / 3)
    third = float(edited.read("t3.logits").reshape(-1).double()[4]
                  - edited.read("t3.logits").reshape(-1).double()[9])
    edited.close()
    assert mine["points"][1]["value"]["value"] == third
    assert mine["points"][0]["delta"]["value"] == 0.0
    bisect = sr.dose_sweep(run, binding, reader, policy=sr.BisectDoses(budget=4))
    assert bisect["runs"] <= 4


# --------------------------------------------------------------------------- 5: ledger


def test_ledger_equals_the_table_mass_row_by_row(debugger):
    run = debugger.run([1, 5, 9])
    run.until("t5.logits")                                           # rows 3..5 generated
    ledger = sr.lifetime_ledger(run, min_mass=0.1)
    check_bounded(ledger)
    names = [b["symbol"] for b in ledger["bindings"]]
    assert ledger["rows"] == [2, 6] and ledger["count"] == 4
    mass = nums_values(ledger["mass"])
    for i, j in enumerate(range(2, 6)):
        table = symbols.table(run, rows=str(j))
        tensors = table.tensors
        for b, name in enumerate(tensors["bindings"]):
            hand = sum(float(m[b].sum()) for (row, _), m in tensors["mass"].items() if row == j)
            assert mass[names.index(name), i] == pytest.approx(hand, abs=1e-12)
    t0 = ledger["bindings"][names.index("t0")]
    assert len(t0["strip"]) == 4 and set(t0["strip"]) <= set("#.-?")
    assert ledger["bindings"][names.index("t5")]["strip"][:3] == "---"   # not yet written
    table = symbols.table(run, ledger="all", limit=2)
    verify_record(table.records[0])
    assert [b["symbol"] for b in table.report["ledger"]["bindings"]] == ["t0", "t1"]
    assert nums_values(table.report["ledger"]["mass"]).tolist() == mass[:2].tolist()


# --------------------------------------------------------------------------- 6: identity


def test_interface_witness_only_for_equal_arguments_and_different_results(debugger):
    def row(prompt, name, **kw):
        run = debugger.run(prompt, name=name)
        run.until("t3.logits")
        binding = next(b for b in _bindings(run) if b.name == "t1")
        return sr.interface_row(run, binding, **kw)

    a, same = row(PROMPT, "a"), row(PROMPT, "b")
    other_reader = row([1, 5, 9, 7], "c")          # t1's cells unchanged, read by another row
    other_cell = row([1, 6, 9, 3], "d")
    assert sr.interface_compare(a, same) == "agrees"
    assert sr.interface_compare(a, other_reader) == "witness"
    assert sr.interface_compare(a, other_cell) == "other-arguments"
    sets = [symbols.Candidates("small", (2, 3, 4))]
    assert sr.interface_compare(a, row(PROMPT, "e", sets=sets)) == "other-scope"
    found = sr.witnesses([a, same, other_reader, other_cell])
    assert found["pairs"]["witness"] == 2 and found["pairs"]["agrees"] == 1
    assert found["verdict"].startswith("counterexample")
    supplied = [row(p, n, arguments={"x": 1}, sets=sets)
                for p, n in ((PROMPT, "f"), ([1, 5, 9, 7], "g"))]
    relation = sr.interface_compare(*supplied)
    assert relation in ("agrees", "witness")
    assert (relation == "agrees") == (supplied[0].shown["result"] == supplied[1].shown["result"])
