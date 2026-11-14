"""Shared setup for the showcase jobs (advisor memo 2026-11-14): model load, panels, carrier rule.

Panels are the two-hop Run 1 items (``r1_items.json``), the B1 candidate sets and truths
(``b1_sets.json``) and the B1 correctness (``b1-score.json``), copied into the payload from
``results/twohop-20261113/next/``. The carrier is the frozen B1 rule: L20 KV6 at R_argmax, the
argmax of the answer row's L20 h12+h13 attention over the span (``circuit_map.slot_rows``).
"""
import json
import os
import time
from pathlib import Path

import torch

from mdb.analysis import circuit_map as cm

MODEL = "/data/a/llm-models/Qwen3-1.7B-Base"
SAE_DIR = "/data/a/llm-models/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50"
TC_DIR = "/data/a/llm-models/qwen3-1.7b-transcoders-lowl0"
CL, CG = 20, 6
T0 = time.monotonic()
HERE = Path(os.environ.get("DATA", "."))
# TODO(mdb-feature P7): prompt set with roles/vars/pairs (@carrier, $answer, $foil) loaded once — 14 of 14 drivers re-read items/sets/score JSON by hand and re-index them.
SPEC = json.load(open(HERE / "r1_items.json"))
SETS = json.load(open(HERE / "b1_sets.json"))
SCORE = json.load(open(HERE / "b1-score.json"))["per_item"]
CARRIER = cm.Slot("carrier", "carrier", "R_argmax", layers=(CL,), kv=(CG,), rule_layer=CL,
                  rule_heads=(12, 13))


def log(msg):
    print(f"[{time.monotonic() - T0:7.1f}s] {msg}", flush=True)


def load():
    from mdb.repl.__main__ import _load

    torch.set_grad_enabled(False)
    return _load(Path(MODEL), "bf16", "cuda", True, None)


def items(group):
    return [i for i in SPEC["items"] if i["group"] == group]


# TODO(mdb): use cm.slot_rows with a Slot whose layers/kv come from the map's model entry instead of a per-script carrier-row wrapper (gap audit §1 carrier-row row).
# TODO(mdb-feature P11): Slot taking layers/kv per model — exp6 re-implemented slot_rows as crow_of because Slot hard-codes layer and KV.
def carrier_row(run, item):
    return cm.slot_rows(CARRIER, run, {"name": item["id"], "span": item["span"],
                                       "last": len(item["ids"]) - 1})[0]


def kept(logits, toks):
    lg = logits.reshape(-1).float()
    return {"logits": [float(lg[t]) for t in toks], "argmax": int(lg.argmax())}


def margin(logits, a, b):
    lg = logits.reshape(-1).float()
    return float(lg[a] - lg[b])


# TODO(mdb): use mdb.analysis.verdict.spacing (analysis/verdict.py:59) instead of a hand-rolled bf16 spacing (gap audit §1 bf16 spacing row).
def spacing(x):
    """bf16 spacing at |x| (8 bits of mantissa incl. hidden: 2^(e-7))."""
    import math
    x = abs(float(x))
    if x == 0:
        return 2.0 ** -133
    return 2.0 ** (math.floor(math.log2(x)) - 7)


# TODO(mdb): use supplied.judge(floor_spacings=, extra_floor=) / verdict.spacing instead of floor_of (gap audit §1 bf16 spacing row, P1 cheap part).
# TODO(mdb-feature P1): Branches record dM, floor in spacings and in floors per branch — every driver attaches the floor by hand.
def floor_of(logits, a, b, extra=0.0):
    """2 bf16 spacings at the larger |logit| of the pair (the B1/P6 wording that held) plus a
    measured kernel-path delta."""
    lg = logits.reshape(-1).float()
    return 2 * spacing(max(abs(float(lg[a])), abs(float(lg[b])))) + abs(extra)


# TODO(mdb-feature P8): dbg.records_to(path) / attached project store so every seal, verify and judge appends its full record, plus script_sha256 in procedure — results are dumped as ad-hoc JSON and driver custody is not provable.
def dump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(path, "w"), indent=1, default=float)
