"""Find the Qwen2.5-7B value-reader address on discovery descriptors, then hold it fixed."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import DynamicCache

from generality import capture, load
from strong_worker import Checkpoint, normalize_to, projected_operator, row_space


BATCH = 12
RANKS = (0, 3, 6, 12, 19, 24, 48, 128)


def cpu_value(cell, group, row):
    return cell[1][0, group, row].cpu().double().numpy()


def screen_row(model, item, donor, same, sites):
    native = Checkpoint(model, item["token_ids"], item["descriptor_row"])
    counter = Checkpoint(model, donor["token_ids"], donor["descriptor_row"])
    control = Checkpoint(model, same["token_ids"], same["descriptor_row"])
    effects = []
    original, target = item["answer"], donor["answer"]
    with torch.no_grad():
        for start in range(0, len(sites), (BATCH - 2) // 2):
            selected = sites[start:start + (BATCH - 2) // 2]
            data = []
            for layer, (k, v, sliding) in enumerate(native.parent):
                keys = k.expand(BATCH, -1, -1, -1)
                values = v.expand(BATCH, -1, -1, -1)
                relevant = [(j, group) for j, (l, group) in enumerate(selected) if l == layer]
                if relevant:
                    values = values.clone()
                    for j, group in relevant:
                        recipient = cpu_value(native.parent[layer], group, item["descriptor_row"])
                        cross = cpu_value(counter.parent[layer], group, donor["descriptor_row"])
                        other = cpu_value(control.parent[layer], group, same["descriptor_row"])
                        matched = recipient + normalize_to(other - recipient, np.linalg.norm(cross - recipient))
                        for idx, replacement in ((2*j+1, cross), (2*j+2, matched)):
                            values[idx, group, item["descriptor_row"]] = torch.as_tensor(
                                replacement, device=values.device, dtype=values.dtype)
                data.append((keys, values, sliding))
            cache = DynamicCache(data, config=model.config)
            logits = model(input_ids=native.last.expand(BATCH, -1), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).logits[:, -1]
            margin = (logits[:, target].double() - logits[:, original].double()).cpu().numpy()
            effects.extend([[float(margin[2*j+1] - margin[0]), float(margin[2*j+2] - margin[0])]
                            for j in range(len(selected))])
    return effects


def fitted_axes(writes, labels, width=48):
    countries = list(dict.fromkeys(labels))
    means = np.stack([writes[labels == code].mean(0) for code in countries])
    _, _, vh = np.linalg.svd(means - means.mean(0), full_matrices=False)
    between = vh[:len(means) - 1]
    mapping = dict(zip(countries, means))
    rest = writes - np.stack([mapping[label] for label in labels])
    rest -= rest @ between.T @ between
    _, _, within = np.linalg.svd(rest, full_matrices=False)
    return np.concatenate([between, within[:width - len(between)]])


def capture_site(model, item, layer, group, weights):
    cp = Checkpoint(model, item["token_ids"], item["descriptor_row"], layer, group)
    with torch.no_grad():
        logits, attention = cp.logits(capture=True)
    p = attention.cpu().double().numpy()[weights[0]]
    value = cp.value.cpu().double().numpy()
    w = np.einsum("h,hde,e->d", p, weights[1], value, optimize=True)
    return p, value, w, int(logits.argmax())


def main():
    from mrun import outbox

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.monotonic()
    data = json.loads(Path("generality-panel.json").read_text())
    items = data["capital"]
    labels = list(dict.fromkeys(item["iso"] for item in items))
    grid = {(item["iso"], item["slot"]): item for item in items}
    model, place = load("7b")
    model.requires_grad_(False)
    sites = [(layer, group) for layer in range(12, 28) for group in range(4)]
    screened = []
    for i, iso in enumerate(labels):
        target = labels[(i+1) % len(labels)]
        screened.append(screen_row(model, grid[iso, 0], grid[target, 0], grid[iso, 5], sites))
        if (i+1) % 5 == 0:
            print(f"screen {i+1}/{len(labels)} in {time.monotonic()-started:.1f}s", flush=True)
    metrics = np.asarray(screened)
    paired = metrics[:, :, 0] - metrics[:, :, 1]
    order = sorted(range(len(sites)), key=lambda j: (float(np.median(paired[:, j])),
                                                     float(paired[:, j].mean())), reverse=True)
    layer, group = sites[order[0]]
    outbox.record("selected-address", {"layer": layer, "group": group}, kind="address-selection")
    print(f"sealed L{layer} KV{group}; paired discovery median {np.median(paired[:, order[0]]):.3f}", flush=True)
    weight = projected_operator(model, layer, group)
    train = [r for r in items if r["slot"] in (0, 2, 3, 4)]
    held = [r for r in items if r["slot"] in (1, 6)]
    ordered = train + held
    captures = {(r["iso"], r["slot"]): capture_site(model, r, layer, group, weight) for r in ordered}
    fit = fitted_axes(np.stack([captures[r["iso"], r["slot"]][2] for r in train]),
                      np.asarray([r["iso"] for r in train]))
    blocks = (fit @ weight[1].transpose(1, 0, 2).reshape(fit.shape[1], -1)).reshape(len(fit), len(weight[1]), 128)
    rows = []
    for item in held:
        iso, slot = item["iso"], item["slot"]
        p, value, _, winner = captures[iso, slot]
        target_iso = labels[(labels.index(iso) + 2 + slot//5) % len(labels)]
        donor = grid[target_iso, slot]
        cross = captures[target_iso, slot][1] - value
        same = captures[iso, 7-slot][1] - value
        op = np.einsum("h,rhe->re", p, blocks)
        q = row_space(op)
        edits = {}
        for rank in RANKS:
            basis = q[:, :rank]
            s, d = (u - basis @ (basis.T @ u) if rank < 128 else np.zeros_like(u) for u in (same, cross))
            edits[f"{rank}.cross"], edits[f"{rank}.same"] = d, normalize_to(s, np.linalg.norm(d))
        cp = Checkpoint(model, item["token_ids"], item["descriptor_row"], layer, group)
        results = cp.run_branches(edits, item["answer"], donor["answer"], batch_size=BATCH)
        rows.append({"descriptor": item["descriptor"], "iso": iso, "native_correct": winner == item["answer"],
                     "ranks": {str(r): {k: results[f"{r}.{k}"][0] - results[f"{r}.{k}"][3]
                                         for k in ("cross", "same")} for r in RANKS}})
    report = {"schema": "mdb-qwen7b-address-screen-v1", "device": torch.cuda.get_device_name(),
              "placement": place, "selected": [layer, group], "n": len(rows),
              "screen_sites": sites, "screen_rows": screened, "screen_selection_order": order,
              "ranks": RANKS, "heldout": rows, "elapsed_s": time.monotonic() - started}
    outbox.report(report)
    outbox.put_file("parameter-artifacts.json")


if __name__ == "__main__":
    main()
