# Instrument Trial: arbitrate a reading against the native consumer

A standard interpretability instrument — single-step activation patching, a linear or
dictionary probe, a cosine-similarity readout, an SAE ablation — produces a *reading*.
A reading is a candidate, not a verdict. The `saturn_pub.trial` module lets you take a
reading a standard instrument declared and let the **unchanged native consumer** (the
rest of the model, run to completion) decide whether that reading holds, inverts, or is
inconclusive — using saturn-pub's own Session / fork / compare / Receipt.

Importing the module never imports torch. The offline verifier that re-derives the shipped
Instrument Trial case verdicts from a hash-pinned receipt bundle (`verify_bundle`, formerly
`saturn-pub-trial-verify`) moved with its bundle to the
[saturn-lab research repository](https://github.com/JHollenb/saturn-lab/blob/main/docs/trial-verify.md) (`saturn_lab.trial`).

## Arbitrate your own reading

```python
from saturn_pub import Act
from saturn_pub.trial import Reading, DecisionRule, arbitrate

reading = Reading(
    instrument="single-site activation patching",
    claim="no necessary component: single-site ablation leaves the output intact",
    asserts_effect=False,  # the instrument says the carrier is NOT load-bearing
)

rule = DecisionRule(
    name="consumer-necessity",
    version="1",
    metric="target_removed",  # key the effect evaluator returns; higher = more "present"
    present_threshold=0.5,
    absent_threshold=0.15,
    require_sham_flat=True,
    sham_metric="sham_removed",
)


def effect(branches):  # consumer closure: read the finished branches
    native = branches["native"].read("output").tolist()[0]
    candidate = branches["candidate"].read("output").tolist()[0]
    out = {"target_removed": native - candidate}
    if "sham" in branches:
        out["sham_removed"] = native - branches["sham"].read("output").tolist()[0]
    return out


row = arbitrate(
    session,
    reading,
    rule,
    effect=effect,
    candidate=ablate_across_steps,
    sham=single_site_ablation,
    steps=3,
)
print(row.verdict)  # "invert", "agree", or "inconclusive"
```

`arbitrate` forks the parent into a native arm, a candidate arm (your instrument's
intervention), and an optional sham arm; runs the real remaining model on each; then
applies the **frozen** `DecisionRule` and compares the resulting class to what the reading
asserted:

| reading asserts | consumer shows | verdict |
| --- | --- | --- |
| effect absent | effect present | **invert** |
| effect present | effect absent | **invert** |
| matches | matches | **agree** |
| anything | ambiguous band | **inconclusive** |
| declined | anything | **inconclusive** |
| anything | a control failed | **inconclusive** |

Controls are part of the verdict. `require_exact_gate` (default on) reruns the unmodified
path and requires it to reproduce bit-for-bit before any result is read; `require_sham_flat`
requires the sham intervention's effect to stay within `sham_tolerance`. A result whose
controls fail is `inconclusive`, never a verdict.

### What `arbitrate` takes

- `session_or_adapter` — a live `Session`, or an `Adapter` plus a `parent` StateCut.
- `reading` — a `Reading` (see the seam below).
- `rule` — a `DecisionRule`; its `fingerprint` is recorded on the row.
- `effect` — a consumer-closure evaluator `(branches) -> metrics`. `branches` is
  `{"native", "candidate"[, "sham"]}` finished Sessions; it must return the rule's
  `metric` (and `sham_metric` when required). Higher metric = stronger consumer evidence
  that the thing the reading was about is real.
- `candidate` / `native` / `sham` — each an `Act`, a sequence of `Act`s (applied then run
  `steps`), or a driver callable `(branch) -> None` that drives a forked branch to the
  consumer-observable end (use a callable when the intervention is scheduled across
  steps, as a distributed store requires).
- `steps` — continuation budget for the default native arm and the exact-replay gate.

The returned `TrialRow` records the reading, the frozen rule, the verdict, the
classification, the consumer effect, the controls, the raw measurements, the parent cut,
and a content-sealed `Receipt`. `TrialRow.to_dict()` is a consumer-gated verdict row.

### Seam for an external reader (circuit-tracer)

A reading does not have to be declared by hand. `Reading.from_external` tags one produced
by another tool so its provenance stays explicit:

```python
reading = Reading.from_external(
    "circuit-tracer",
    claim="this edge is not load-bearing",
    asserts_effect=False,
)
```

This is the seam the circuit-tracer integration uses: `saturn_pub.interop.circuit_tracer`
takes each edge attribution from the tracer, expresses it as a `Reading`, and arbitrates it by
native continuation exactly as above. See [circuit-tracer interop](circuit-tracer.md) for the
API and the preregistered Gemma-2-2B results.

## The seven traps

The measurement failure modes that motivated the whole program, each hit in practice and
now gated against, are available as a programmatic checklist:

```python
from saturn_pub.trial import traps

for trap in traps():
    print(trap.number, trap.name, "->", trap.gate)
```

| # | Trap | The gate that kills it |
| --- | --- | --- |
| 1 | The latent-only false positive | Confirm every internal claim at an observable the model actually serves (the two-consumer rule). |
| 2 | Contrast collapse inflates alignment | Verify baseline contrast viability; report baseline-normalized progress, never raw alignment. |
| 3 | The scaffold dominates similarity | Test with semantic contrasts, or not at all. |
| 4 | A clean output is not a correct output | Output quality checks cannot substitute for output content checks. |
| 5 | Terminal readout masquerades as origin | Cross-check late-site interventions with delta-based screens first. |
| 6 | Relaxation artifacts read as structure | Derived graph objects are search guides, never certificates. |
| 7 | A live site is not a circuit | Behavioral liveness is a candidate; promotion needs the full battery and a control designed to kill it. |

## Runnable example

```bash
python examples/instrument_trial.py
```

It arbitrates the same distributed-store ablation on the supplied redundant-writer circuit
under two readings: a naive single-site reading inverts,
and a consumer-gated reading agrees. The arbiter is the consumer; the verdict depends only
on what the instrument claimed about the same measured effect. The report is written to
`outputs/instrument-trial/report.json`.
