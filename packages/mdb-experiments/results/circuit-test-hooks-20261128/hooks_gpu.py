"""`circuit test` wall time / K/V copies / peak memory with the layer-call counting hooks foreign
(old behaviour, before cd4431f) versus own (current code), on a real model on GPU.

Arm "own": current code. Arm "foreign": `saturn_pub.core.own_hook` patched to the identity for
the duration of the call, so the hooks `circuit_test._Calls.__enter__` registers (it imports
`own_hook` lazily, per call) carry no `_saturn_own_hook` marker and `DecoderAdapter._foreign_hooks`
sees them as foreign. Each arm is verified two ways: the markers on the hooks `_Calls` registered,
and the results of every `_foreign_hooks` call made during the test.

env: HK_MODELS (comma list of paths | tiny:qwen2) HK_CTX (comma list of context lengths)
     HK_REPEATS (timed repeats per arm) HK_OUT (json path) HK_DEVICE (cuda)
"""
import gc, json, os, statistics, sys, time, traceback
from collections import Counter

import torch
import transformers
from transformers import DynamicCache

import saturn_pub.core as SC
from saturn_pub.adapters import decoder as D

import mdb
from mdb.analysis import circuit_test, circuits
from mdb.ops import dispatch

torch.set_grad_enabled(False)
MODELS = [m for m in os.environ.get("HK_MODELS", "tiny:qwen2").split(",") if m]
CTXS = [int(x) for x in os.environ.get("HK_CTX", "32").split(",") if x]
REPEATS = int(os.environ.get("HK_REPEATS", "1"))
OUT = os.environ.get("HK_OUT", "out/result.json")
DEV = os.environ.get("HK_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
CUDA = DEV.startswith("cuda")
T0 = time.perf_counter()


def log(*a):
    print(f"[{time.perf_counter() - T0:7.1f}s]", *a, flush=True)


def sync():
    if CUDA:
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- instrumentation

stats = Counter()
_orig_fh, _orig_update, _orig_cache = D.DecoderAdapter._foreign_hooks, DynamicCache.update, D.DecoderAdapter._cache
_orig_enter = circuit_test._Calls.__enter__
_orig_own = SC.own_hook
_in_fill = [0]


def fh(self, index):
    r = _orig_fh(self, index)
    stats["foreign_true" if r else "foreign_false"] += 1
    return r


def upd(self, key, value, *a, **k):
    b = key.numel() * key.element_size() + value.numel() * value.element_size()
    stats["update_calls"] += 1
    stats["update_bytes"] += b
    if _in_fill[0]:
        stats["fill_update_calls"] += 1
        stats["fill_update_bytes"] += b
    return _orig_update(self, key, value, *a, **k)


def cache(self, keys, values, layer_index):
    stats["cache_fills"] += 1
    stats["cache_fill_kv_bytes"] += sum(t.numel() * t.element_size() for t in list(keys) + list(values))
    _in_fill[0] += 1
    try:
        return _orig_cache(self, keys, values, layer_index)
    finally:
        _in_fill[0] -= 1


def enter(self):
    r = _orig_enter(self)
    hooks = [h for m in self.modules for tab in (m._forward_hooks, m._forward_pre_hooks)
             for h in tab.values()]
    marked = sum(bool(getattr(h, "_saturn_own_hook", False)) for h in hooks)
    stats["calls_hooks_registered"] += len(hooks)
    stats["calls_hooks_marked_own"] += marked
    return r


D.DecoderAdapter._foreign_hooks = fh
DynamicCache.update = upd
D.DecoderAdapter._cache = cache
circuit_test._Calls.__enter__ = enter


def set_arm(arm):
    SC.own_hook = _orig_own if arm == "own" else (lambda hook: hook)


# --------------------------------------------------------------------------- model + prompts

FILLER = ("The history of computing spans centuries, from the abacus and the astrolabe to the analytical "
          "engine designed by Charles Babbage and programmed by Ada Lovelace. In the twentieth century, "
          "vacuum tubes gave way to transistors, and transistors to integrated circuits. Alan Turing "
          "formalised computation, John von Neumann described the stored-program architecture, and later "
          "engineers built machines that filled rooms before shrinking to fit in a pocket. ") * 8
CLEAN_Q = " Question: The Eiffel Tower is located in the city of"
CORR_Q = " Question: The Colosseum is located in the city of"


def load(model):
    if model.startswith("tiny:"):
        dbg = mdb.open_tiny(model[5:], "bf16", device=DEV, project=False)
        return dbg, None, "bf16"
    from transformers import AutoTokenizer
    from mdb.engine.models import load_local
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    return mdb.attach(load_local(model, dtype="bf16", device=DEV), tok, project=False), tok, "bf16"


def prompts(tok, ctx):
    """clean / corrupt token ids of ~ctx tokens (shared filler prefix, the question last) and the
    margin M[a,b] (a = answer of clean, b = answer of corrupt)."""
    if tok is None:
        n = max(ctx, 4)
        base = [(i * 7 + 3) % 30 + 1 for i in range(n)]
        clean, corr = base[:], base[:]
        corr[n // 2] = (corr[n // 2] + 5) % 30 + 1
        return clean, corr, 4, 9
    q_clean, q_corr = tok(CLEAN_Q)["input_ids"], tok(CORR_Q)["input_ids"]
    fill = tok(FILLER)["input_ids"]
    k = max(ctx - max(len(q_clean), len(q_corr)), 0)
    assert len(fill) >= k, (len(fill), k)
    a, b = tok(" Paris")["input_ids"], tok(" Rome")["input_ids"]
    return fill[:k] + q_clean, fill[:k] + q_corr, a[0], b[0]


def gpu_info():
    if not CUDA:
        return {"device": DEV}
    return {"device": DEV, "name": torch.cuda.get_device_name(0),
            "total_mb": round(torch.cuda.get_device_properties(0).total_memory / 2**20)}


# --------------------------------------------------------------------------- one test

def one_test(run, circuit, ref, arm):
    set_arm(arm)
    stats.clear()
    gc.collect()
    if CUDA:
        torch.cuda.reset_peak_memory_stats()
    sync()
    t = time.perf_counter()
    try:
        res = circuits.test(run, circuit, ref, name="clean")["result"]
    finally:
        sync()
        dt = time.perf_counter() - t
        set_arm("own")
    peak = torch.cuda.max_memory_allocated() / 2**20 if CUDA else 0.0
    margins = {k: v["value"] for k, v in res["margins"].items()}
    ratios = res["ratios"]
    ratios = ({k: ratios[k]["value"] for k in ("faithfulness", "knockout_share")}
              if "faithfulness" in ratios else {"state": ratios.get("state")})
    passes = {k: {"seconds": v["seconds"]["value"],
                  "entered": v["calls"]["entered"]["value"], "completed": v["calls"]["completed"]["value"]}
              for k, v in res["cost"]["per_pass"].items()}
    return {"arm": arm, "seconds": dt, "peak_mb": round(peak, 1), "stats": dict(stats),
            "margins": margins, "ratios": ratios, "reading": {k: v for k, v in res["reading"].items() if k != "rule"},
            "full_equals_ref": res.get("full_equals_ref"), "per_pass": passes,
            "internal_seconds": res["cost"]["seconds"]["value"]}


def summarize(rows):
    secs = [r["seconds"] for r in rows]
    s0 = rows[0]["stats"]
    return {"n": len(rows), "median_s": statistics.median(secs), "min_s": min(secs), "max_s": max(secs),
            "all_s": secs, "peak_mb_max": max(r["peak_mb"] for r in rows),
            "peak_mb_all": [r["peak_mb"] for r in rows],
            "stats_identical_across_repeats": all(r["stats"] == s0 for r in rows), "stats": s0}


def bench(model):
    out = {"model": model}
    if CUDA:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    dbg, tok, dtype = load(model)
    sync()
    out.update(dtype=dtype, load_s=round(time.perf_counter() - t, 2),
               weights_mb=round(torch.cuda.memory_allocated() / 2**20, 1) if CUDA else 0.0)
    cfg = dbg.adapter.model.config if hasattr(dbg, "adapter") else None
    out["config"] = {k: getattr(cfg, k, None) for k in ("model_type", "num_hidden_layers", "num_attention_heads",
                                                         "num_key_value_heads", "hidden_size", "intermediate_size")}
    log("loaded", model, out["load_s"], "s", out["weights_mb"], "MB", out["config"])
    out["contexts"] = []
    for ctx in CTXS:
        clean, corr, a, b = prompts(tok, ctx)
        c = {"ctx_target": ctx, "len_clean": len(clean), "len_corrupt": len(corr), "margin": [a, b]}
        if tok is not None:
            c["answer_tokens"] = [tok.decode([a]), tok.decode([b])]
        ops = dbg.ops()
        dispatch(ops, "start", {"prompt": clean, "name": "clean"})
        dispatch(ops, "until", {"target": f"t{len(clean) - 1}.logits"})
        dispatch(ops, "start", {"prompt": corr})
        dispatch(ops, "until", {"target": f"t{len(corr) - 1}.logits"})
        sync(); t = time.perf_counter()
        built = dispatch(ops, "circuit", {"target": f"M[{a},{b}]", "top": 3, "depth": 2})
        sync(); c["build_s"] = round(time.perf_counter() - t, 3)
        run, ref = ops.run, dbg.runs["clean"]
        circuit = circuits.ledger(run)[built["id"]]
        log(f"ctx {ctx}: lens {len(clean)}/{len(corr)} built circuit in {c['build_s']}s")
        warm = {arm: one_test(run, circuit, ref, arm) for arm in ("own", "foreign")}
        c["warmup_s"] = {arm: round(w["seconds"], 3) for arm, w in warm.items()}
        rows = {"own": [], "foreign": []}
        for i in range(REPEATS):
            order = ("foreign", "own") if i % 2 else ("own", "foreign")
            for arm in order:
                rows[arm].append(one_test(run, circuit, ref, arm))
            log(f"ctx {ctx} rep {i}: " + " ".join(f"{arm}={rows[arm][-1]['seconds']:.3f}s" for arm in order))
        allrows = {arm: [warm[arm]] + rows[arm] for arm in rows}
        c["arms"] = {arm: summarize(rows[arm]) for arm in rows}
        # verification: was each arm really own / foreign?
        ver = {}
        for arm, rs in allrows.items():
            ft = sum(r["stats"].get("foreign_true", 0) for r in rs)
            ff = sum(r["stats"].get("foreign_false", 0) for r in rs)
            reg = sum(r["stats"].get("calls_hooks_registered", 0) for r in rs)
            mk = sum(r["stats"].get("calls_hooks_marked_own", 0) for r in rs)
            ver[arm] = {"foreign_hooks_true": ft, "foreign_hooks_false": ff,
                        "calls_hooks_registered": reg, "calls_hooks_marked_own": mk,
                        "ok": (ft == 0 and ff > 0 and mk == reg > 0) if arm == "own"
                        else (ff == 0 and ft > 0 and mk == 0 and reg > 0)}
        c["verification"] = ver
        m0 = allrows["own"][0]
        same = all(r["margins"] == m0["margins"] and r["ratios"] == m0["ratios"] and r["reading"] == m0["reading"]
                   for rs in allrows.values() for r in rs)
        c["results_identical_across_arms_and_repeats"] = same
        c["margins"] = m0["margins"]; c["ratios"] = m0["ratios"]; c["reading"] = m0["reading"]
        c["full_equals_ref"] = m0["full_equals_ref"]
        c["per_pass_own_first"] = rows["own"][0]["per_pass"] if rows["own"] else m0["per_pass"]
        c["per_pass_foreign_first"] = rows["foreign"][0]["per_pass"] if rows["foreign"] else warm["foreign"]["per_pass"]
        med = {arm: c["arms"][arm]["median_s"] for arm in rows}
        c["speedup_median_foreign_over_own"] = med["foreign"] / med["own"] if med["own"] else None
        log(f"ctx {ctx}: median own {med['own']:.3f}s foreign {med['foreign']:.3f}s; verification "
            f"{ {a: v['ok'] for a, v in ver.items()} }; identical {same}")
        out["contexts"].append(c)
        circuits._LEDGERS.pop(run, None)
        del ops, run, ref, circuit
        gc.collect()
    del dbg
    circuits._LEDGERS.clear()
    gc.collect()
    if CUDA:
        torch.cuda.empty_cache()
    return out


def main():
    rev = open("REVISION").read().strip() if os.path.exists("REVISION") else "unknown"
    res = {"question": "circuit test: counting hooks foreign (pre-cd4431f) vs own (current)",
           "revision": rev, "torch": torch.__version__, "transformers": transformers.__version__,
           "cuda": torch.version.cuda, "gpu": gpu_info(), "repeats": REPEATS, "contexts": CTXS,
           "python": sys.version.split()[0], "models": []}
    log("env", json.dumps({k: v for k, v in res.items() if k != "models"}))
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    rc = 0
    for model in MODELS:
        if not model.startswith("tiny:") and not os.path.isdir(model):
            res["models"].append({"model": model, "error": "path not found"}); log("missing", model); continue
        try:
            res["models"].append(bench(model))
        except Exception as e:
            traceback.print_exc()
            res["models"].append({"model": model, "error": repr(e)}); rc = 1
        json.dump(res, open(OUT, "w"), indent=1, default=str)
    res["total_s"] = round(time.perf_counter() - T0, 1)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print("RESULT_JSON " + OUT, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
