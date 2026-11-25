"""Cross-validated recovery ladders and same-checkpoint Qwen2.5 value interventions."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, DynamicCache


MODEL = Path("/data/a/llm-models/Qwen2.5-1.5B")
LAYER = 22
GROUP = 1
BATCH = 16
RANDOM_REPEATS = 8
DOSES = (-0.1, -0.025, 0.025, 0.1, 0.5, 1.0)
RANKS = (0, 3, 6, 12, 19, 24, 48, 96, 128)


def norm(x):
    return float(np.linalg.norm(x))


def normalize_to(x, length):
    size = norm(x)
    return x * (length / size) if size else np.zeros_like(x)


def perpendicular(x, basis):
    return x - basis @ (basis.T @ x)


class Checkpoint:
    """Hugging Face incremental replay, with a fresh cache view per branch."""

    def __init__(self, model, token_ids, row, layer=LAYER, group=GROUP):
        self.model = model
        self.row, self.layer, self.group = row, layer, group
        device = getattr(model, "_observer_input_device", model.device)
        ids = torch.tensor([token_ids], device=device)
        self.last = ids[:, -1:]
        with torch.no_grad():
            cached = model.model(input_ids=ids[:, :-1], use_cache=True).past_key_values
        self.parent = tuple(cached)
        self.value = self.parent[layer][1][0, group, row].clone()
        self.mask = torch.zeros(self.parent[layer][1].shape[:3], dtype=torch.bool, device=self.value.device)
        self.mask[0, group, row] = True

    def logits(self, replacements=None, *, capture=False):
        batch = 1 if replacements is None else replacements.shape[0]
        data = []
        for index, (key, value, sliding) in enumerate(self.parent):
            key = key.expand(batch, -1, -1, -1)
            value = value.expand(batch, -1, -1, -1)
            if index == self.layer and replacements is not None:
                value = torch.where(self.mask[..., None], replacements[:, None, None, :], value)
            data.append((key, value, sliding))
        cache = DynamicCache(data, config=self.model.config)
        result = self.model(input_ids=self.last.expand(batch, -1), past_key_values=cache,
                            use_cache=True, logits_to_keep=1, output_attentions=capture)
        probs = result.attentions[self.layer][0, :, 0, self.row] if capture else None
        return result.logits[:, -1], probs

    def differentiate(self, original, alternate):
        value = self.value.detach()[None].requires_grad_(True)
        with torch.enable_grad():
            logits, _ = self.logits(value)
            margin = logits[0, alternate] - logits[0, original]
            derivative, = torch.autograd.grad(margin, value)
        return derivative[0].detach().cpu().double().numpy(), logits[0].detach()

    def run_branches(self, edits, original, alternate, batch_size=BATCH):
        base = self.value.cpu().double().numpy()
        results = {}
        labels = list(edits)
        for start in range(0, len(labels), batch_size - 1):
            block = labels[start:start + batch_size - 1]
            array = np.stack([base, *(base + edits[key] for key in block),
                              *([base] * (batch_size - len(block) - 1))])
            values = torch.as_tensor(array, device=self.value.device, dtype=self.value.dtype)
            with torch.no_grad():
                logits, _ = self.logits(values)
            margins = (logits[:, alternate].double() - logits[:, original].double()).cpu().tolist()
            winners = logits.argmax(dim=-1).cpu().tolist()
            for key, margin, winner, applied in zip(
                    block, margins[1:], winners[1:], values[1:].cpu().double().numpy()):
                results[key] = (margin, winner, applied - base, margins[0])
        return results


def projected_operator(model, layer=LAYER, group=GROUP):
    config = model.config
    query_heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
    per_group = query_heads // kv_heads
    use = slice(group * per_group, (group + 1) * per_group)
    weight = model.model.layers[layer].self_attn.o_proj.weight.detach().cpu().double().numpy()
    blocks = weight.reshape(weight.shape[0], query_heads, -1).transpose(1, 0, 2)[use]
    return use, blocks


def capture_write(model, item, weight):
    cp = Checkpoint(model, item["token_ids"], item["descriptor_row"])
    with torch.no_grad():
        logits, p = cp.logits(capture=True)
    use, blocks = weight
    p = p.cpu().double().numpy()[use]
    value = cp.value.cpu().double().numpy()
    write = np.einsum("h,hde,e->d", p, blocks, value, optimize=True)
    return p, value, write, int(logits[0].argmax())


def fold_readout(writes, items, labels, held_fold, max_rank):
    """Between-country directions first, then within-country residual variance."""
    training = np.array([item["fold"] != held_fold for item in items])
    countries = np.array([item["iso"] for item in items])
    means = np.stack([writes[training & (countries == label)].mean(0) for label in labels])
    center = means.mean(0)
    centered = means - center
    _, singular, vh = np.linalg.svd(centered, full_matrices=False)
    count = len(labels) - 1
    if singular[count - 1] <= 1e-10:
        raise RuntimeError("training country-centroid span is rank deficient")
    country_axes = vh[:count]
    by_label = dict(zip(labels, means))
    residual = writes[training] - np.stack([by_label[c] for c in countries[training]])
    residual -= (residual @ country_axes.T) @ country_axes
    _, nuisance_s, nuisance = np.linalg.svd(residual, full_matrices=False)
    extra = max_rank - count
    if nuisance_s[extra - 1] <= 1e-10:
        raise RuntimeError("insufficient within-country variation for the declared rank curve")
    readout = np.concatenate([country_axes, nuisance[:extra]])
    return readout, center, centered @ readout.T


def row_space(operator):
    q, r = np.linalg.qr(operator.T, mode="reduced")
    if (np.abs(np.diag(r)) < 1e-10).any():
        raise RuntimeError("observer lost a declared independent coordinate")
    return q


def measures(cp, item, alternate, dcross, dsame, operator, ranks, seed, *, extra_doses=False,
             seal=None):
    original, target = item["answer"], alternate["answer"]
    gradient, differentiable_logits = cp.differentiate(original, target)
    with torch.no_grad():
        baseline, _ = cp.logits()
        sham, _ = cp.logits(cp.value[None])
    base = float(baseline[0, target].double() - baseline[0, original].double())
    if not torch.equal(baseline, sham) or not torch.equal(baseline[0], differentiable_logits):
        raise RuntimeError("unaltered, reinstalled and differentiable checkpoint branches diverged")

    q = row_space(operator)
    dimension = gradient.size
    planned, metadata = {"zero": np.zeros(dimension), "full": dcross}, {}
    rng = np.random.default_rng(seed)
    random_vectors = rng.normal(size=(RANDOM_REPEATS, 2, dimension))
    independent_subspaces = [np.linalg.qr(rng.normal(size=(dimension, 3)), mode="reduced")[0]
                             for _ in range(RANDOM_REPEATS)] if 3 in ranks else []
    for rank in ranks:
        basis = q[:, :rank]
        g_hidden = perpendicular(gradient, basis) if rank < dimension else np.zeros_like(gradient)
        cross = perpendicular(dcross, basis) if rank < dimension else np.zeros_like(dcross)
        same = perpendicular(dsame, basis) if rank < dimension else np.zeros_like(dsame)
        length = norm(cross)
        prefix = f"r{rank}."
        group = {
            "cross": cross, "same_raw": same, "same": normalize_to(same, length),
            "cross_small": 0.025 * cross,
            "gradient_plus": normalize_to(g_hidden, 0.025 * length),
            "gradient_minus": normalize_to(g_hidden, -0.025 * length),
        }
        if rank == 3:
            for i, ((actual, rotated), random_basis) in enumerate(zip(random_vectors, independent_subspaces)):
                group[f"random_kernel_{i}"] = normalize_to(perpendicular(actual, basis), length)
                group[f"random_subspace_{i}"] = normalize_to(perpendicular(rotated, random_basis), length)
            group.update({f"dose_{dose}": dose * cross for dose in DOSES})
            group["visible"] = dcross - cross
            if extra_doses:
                group["visible_small"] = 0.025 * (dcross - cross)
        if rank < dimension and rank != 3:
            for i in range(2):
                group[f"random_kernel_{i}"] = normalize_to(perpendicular(random_vectors[i, 0], basis), length)
        planned.update({prefix + key: delta for key, delta in group.items()})
        meta = {
            "operator_rank": rank, "kernel_dimension": dimension - rank, "cross_norm": length,
            "same_raw_norm": norm(same), "gain": norm(g_hidden), "visible_gain": norm(gradient - g_hidden),
            "local_recovery_rank": int(norm(g_hidden) > 1e-12),
        }
        metadata[rank] = meta

    predictions = {key: float(gradient @ delta) for key, delta in planned.items()}
    prediction_hash = hashlib.sha256(json.dumps(predictions, sort_keys=True).encode()).hexdigest()
    if seal is not None:
        seal(prediction_hash)
    observed = cp.run_branches(planned, original, target)
    batch_zero = observed["zero"][0] - base
    arms = {}
    for key, (margin, winner, realised, batch_base) in observed.items():
        rank_prefix = key.split(".", 1)[0]
        rank = int(rank_prefix[1:]) if rank_prefix.startswith("r") else 0
        arms[key] = {"delta": margin - batch_base, "winner": winner,
                     "predicted": predictions[key], "realised_prediction": float(gradient @ realised),
                     "norm": norm(realised), "observer_delta": norm(operator[:rank] @ realised)}
    return {"native_winner": int(baseline.argmax()), "native_margin": base, "batch_sham_delta": batch_zero,
            "full_gradient_norm": norm(gradient), "prediction_sha256": prediction_hash,
            "rungs": metadata, "arms": arms}, gradient, q


def load_model(tiny):
    if tiny:
        from mdb import open_tiny
        return open_tiny("qwen2", dtype="fp32", project=False).model
    return AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to("cuda").eval()


def tiny_smoke(model):
    item = {"token_ids": [1, 5, 9, 3], "descriptor_row": 1, "answer": 4}
    cp = Checkpoint(model, item["token_ids"], 1, 0, 0)
    rng = np.random.default_rng(27)
    operator = rng.normal(size=(8, 8))
    variant, derivative, _ = measures(cp, item, {"answer": 6}, rng.normal(size=8),
                                       rng.normal(size=8), operator, (0, 3, 6, 8), 11)
    axis = variant["arms"]["r3.dose_0.025"]
    assert abs(axis["delta"] - axis["realised_prediction"]) < 0.001
    assert variant["rungs"][8]["gain"] == 0 and np.isfinite(derivative).all()
    assert variant["arms"]["r3.cross"]["observer_delta"] < 1e-6
    print("tiny: native gradient, finite replay, equal-norm controls and full-rank endpoint verified")


def pilot(model, raw, arrays, seal):
    from safetensors.numpy import load_file
    from mdb.engine.run import tensor_digest

    old = json.loads((raw / "pilot-report.json").read_text())
    captured = load_file(raw / "pilot-operands.safetensors")
    result = []
    for idx, case in enumerate(old["rows"]):
        item = case["item"]
        cp = Checkpoint(model, item["token_ids"], item["descriptor_row"])
        prefix = f"case.{idx}."
        own = captured[prefix + "native.v"].astype("float64")
        if not np.array_equal(own, cp.value.cpu().numpy()):
            raise RuntimeError("native pilot cache differs from archived MDB checkpoint")
        with torch.no_grad():
            native, _ = cp.logits()
        parity = tensor_digest(native[0].cpu()) == case["arms"]["native"]["logits_sha256"]
        alternate = {"answer": case["alternate_answer"]}
        dcross = captured[prefix + "full.v"].astype("float64") - own
        dsame = captured[prefix + "same_country.v"].astype("float64") - own
        row, gradient, basis = measures(cp, item, alternate, dcross, dsame, captured[prefix + "response"],
                                         (3,), 17221 + idx, extra_doses=True,
                                         seal=lambda digest: seal("pilot", idx, digest))
        row.update({"item": item, "alternate_country": case["alternate_country"],
                    "alternate_answer": alternate["answer"], "mdb_native_logit_parity": parity})
        for label, value in (("grad", gradient), ("basis", basis), ("cross", dcross), ("same", dsame)):
            arrays[f"pilot.{idx}.{label}"] = value.astype("float32")
        result.append(row)
    return result


def panel(model, data, arrays, seal):
    items = data["rows"]
    labels = list(dict.fromkeys(item["iso"] for item in items))
    indices = {(item["iso"], item["slot"]): i for i, item in enumerate(items)}
    weight = projected_operator(model)
    arms = [capture_write(model, item, weight) for item in items]
    p, values, writes, native_winners = map(np.stack, zip(*arms))
    readouts = [fold_readout(writes, items, labels, fold, max(RANKS)) for fold in range(5)]
    stacked_blocks = weight[1].transpose(1, 0, 2).reshape(writes.shape[-1], -1)
    folded_blocks = [(u @ stacked_blocks).reshape(len(u), weight[1].shape[0], -1)
                     for u, _, _ in readouts]
    arrays["panel.frozen_readouts"] = np.stack([u for u, _, _ in readouts]).astype("float16")
    arrays["panel.native_values"] = values.astype("float32")
    arrays["panel.routed_probabilities"] = p.astype("float32")
    result = []
    for idx, item in enumerate(items):
        fold, slot, iso = item["fold"], item["slot"], item["iso"]
        other_label = labels[(labels.index(iso) + 1 + 2 * fold + slot // 5) % len(labels)]
        donor_idx = indices[other_label, slot]
        same_idx = indices[iso, (slot + 5) % 10]
        alternate = items[donor_idx]
        u, center, means = readouts[fold]
        op = np.einsum("h,rhe->re", p[idx], folded_blocks[fold])
        coords = u @ (writes[idx] - center)
        passive = {
            rank: labels[int(np.linalg.norm(means[:, :rank] - coords[:rank], axis=1).argmin())]
            for rank in RANKS if rank
        }
        cp = Checkpoint(model, item["token_ids"], item["descriptor_row"])
        if not np.array_equal(values[idx], cp.value.cpu().numpy()):
            raise RuntimeError("reopened panel checkpoint changed its source value")
        row, gradient, _ = measures(cp, item, alternate, values[donor_idx] - values[idx],
                                     values[same_idx] - values[idx], op, RANKS, 40209 + idx,
                                     seal=lambda digest: seal("panel", idx, digest))
        if row["native_winner"] != int(native_winners[idx]):
            raise RuntimeError("reopened panel checkpoint changed the native winner")
        row.update({"item": item, "donor_index": donor_idx, "same_index": same_idx,
                    "alternate_answer": alternate["answer"], "passive": passive})
        arrays[f"panel.{idx}.grad"] = gradient.astype("float32")
        result.append(row)
        if (idx + 1) % 10 == 0:
            print(f"{idx + 1}/{len(items)} panel prompts evaluated", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    if not args.tiny and shutil.disk_usage(MODEL).free < 5_007_000_000:
        raise RuntimeError("expected 7 MB above the 5 GB volume reserve before loading")
    model = load_model(args.tiny).requires_grad_(False)
    if args.tiny:
        tiny_smoke(model)
        return

    from mrun import outbox

    def seal(phase, row, digest):
        outbox.record(f"{phase}.{row}", {"sha256": digest}, kind="prospective-gradient")

    work = Path.cwd()
    arrays = {}
    phase1 = pilot(model, work, arrays, seal)
    print(f"pilot controls, gradients and replays complete in {time.monotonic() - started:.1f}s", flush=True)
    data = json.loads((work / "country-panel.json").read_text())
    phase2 = panel(model, data, arrays, seal)
    report = {"schema": "mdb-strong-visibility-v1", "model": str(MODEL),
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "batch": BATCH,
              "layer": LAYER, "kv_group": GROUP, "ranks": RANKS, "doses": DOSES,
              "random_repeats_at_rank_three": RANDOM_REPEATS, "pilot": phase1, "panel": phase2,
              "elapsed_seconds": time.monotonic() - started}
    wire = json.dumps(report, separators=(",", ":"), allow_nan=False).encode()
    Path("strong-report.json.gz").write_bytes(gzip.compress(wire, mtime=0))
    np.savez_compressed("strong-operands.npz", **arrays)
    size = sum(Path(name).stat().st_size for name in ("strong-report.json.gz", "strong-operands.npz"))
    if size > 4_000_000:
        raise RuntimeError(f"{size} bytes exceeded the admitted compact artifact budget")
    for name in ("strong-report.json.gz", "strong-operands.npz", "parameter-artifacts.json"):
        outbox.put_file(name)
    print(f"Archived {size:,} bytes of result data", flush=True)


if __name__ == "__main__":
    main()
