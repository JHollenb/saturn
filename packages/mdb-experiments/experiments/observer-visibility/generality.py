"""Compare observer ladders across layers, consumers, model sizes and city views."""

import argparse
import gzip
import json
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from strong_worker import Checkpoint, MODEL, fold_readout, normalize_to, projected_operator, row_space


MODEL_7B = MODEL.parent / "Qwen2.5-7B"
D = 128
RANKS = (0, 3, 6, 12, 19, 24, 32, 48, 96, 128)


def capture(model, item, layer, weight):
    cp = Checkpoint(model, item["token_ids"], item["descriptor_row"], layer)
    with torch.no_grad():
        logits, attention = cp.logits(capture=True)
    selected, blocks = weight
    p = attention.cpu().double().numpy()[selected]
    v = cp.value.cpu().double().numpy()
    write = np.einsum("h,hde,e->d", p, blocks, v, optimize=True)
    return p, v, write, int(logits.argmax())


def select_alternate(items, labels, country, fold, slot, own, indices):
    # Advance around the frozen country ring until the candidate answer differs.
    start = labels.index(country) + 1 + 2 * fold + slot // 5
    return next(indices[label, slot] for label in
                (labels[(start + offset) % len(labels)] for offset in range(len(labels)))
                if items[indices[label, slot]]["answer"] != own)


def assay(model, items, layer, batch):
    labels = list(dict.fromkeys(row["iso"] for row in items))
    indices = {(row["iso"], row["slot"]): i for i, row in enumerate(items)}
    weight = projected_operator(model, layer)
    p, values, writes, winners = map(np.stack, zip(*(capture(model, row, layer, weight) for row in items)))
    max_fit = min(D, 8 * len(labels) - 1)
    obs = [fold_readout(writes, items, labels, fold, max_fit) for fold in range(5)]
    flattened = weight[1].transpose(1, 0, 2).reshape(writes.shape[1], -1)
    route_maps = [(u @ flattened).reshape(max_fit, weight[1].shape[0], D) for u, _, _ in obs]
    ranks = sorted({r for r in (*RANKS, len(labels) - 1) if r <= max_fit or r == D})
    rows = []
    for i, item in enumerate(items):
        fold, slot, country = item["fold"], item["slot"], item["iso"]
        donor = select_alternate(items, labels, country, fold, slot, item["answer"], indices)
        same = indices[country, (slot + 5) % 10]
        op = np.einsum("h,rhe->re", p[i], route_maps[fold])
        q = row_space(op)
        d, s = values[donor] - values[i], values[same] - values[i]
        edits = {}
        for r in ranks:
            basis = q[:, :r]
            a = d - basis @ (basis.T @ d) if r < D else np.zeros(D)
            b = s - basis @ (basis.T @ s) if r < D else np.zeros(D)
            edits[f"{r}.cross"] = a
            edits[f"{r}.same"] = normalize_to(b, np.linalg.norm(a))
        cp = Checkpoint(model, item["token_ids"], item["descriptor_row"], layer)
        if not np.array_equal(cp.value.cpu().double().numpy(), values[i]):
            raise RuntimeError("source value changed across checkpoint captures")
        measured = cp.run_branches(edits, item["answer"], items[donor]["answer"], batch_size=batch)
        outcome = {}
        for key, (margin, winner, realised, base) in measured.items():
            r = int(key.split(".")[0])
            outcome[key] = [margin - base, winner, float(np.linalg.norm(op[:r] @ realised))]
        rows.append({"iso": country, "slot": slot, "fold": fold, "descriptor": item["descriptor"],
                     "answer": item["answer"], "baseline_winner": int(winners[i]),
                     "donor_iso": items[donor]["iso"], "donor_answer": items[donor]["answer"],
                     "outcome": outcome})
    return {"layer": layer, "countries": len(labels), "ranks": ranks, "rows": rows}, (obs, writes)


def identity(model, items, views, layer, fitted):
    """Retriever restricted to ten cities of the already supplied country."""
    observers, gallery = fitted
    countries = [item["iso"] for item in items]
    width = len(set(countries)) - 1
    weight = projected_operator(model, layer)
    rows = []
    for view in views:
        i = view["index"]
        item = items[i]
        u, _, _ = observers[item["fold"]]
        _, _, write, _ = capture(model, view, layer, weight)
        candidates = [j for j, country in enumerate(countries) if country == item["iso"]]
        delta = (gallery[candidates] - write) @ u.T
        # The separate slabs show what the newly admitted within-country axes
        # can do after the original country-centroid coordinates are excluded.
        choices = {}
        for end in (3, 12, width, 24, 32, 48, 96, 128):
            choices[str(end)] = candidates[int(np.square(delta[:, :end]).sum(1).argmin())]
            if end > width:
                choices[f"{width}:{end}"] = candidates[int(np.square(delta[:, width:end]).sum(1).argmin())]
        rows.append({"index": i, "view": view["view"], "text": view["text"],
                     "iso": item["iso"], "descriptor": item["descriptor"], "fold": item["fold"],
                     "lexical_final_token_same": (item["token_ids"][item["descriptor_row"]] ==
                                                 view["token_ids"][view["descriptor_row"]]),
                     "choices": choices})
    return {"country_centroid_rank": width, "gallery_per_country": 10, "rows": rows}


def load(mode):
    if mode == "7b":
        # Keep the first five blocks and embeddings in Accelerate's host
        # weight tier. The remaining BF16 weights stay resident on CUDA.
        mapping = {"model.embed_tokens": "cpu", "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0}
        mapping.update({f"model.layers.{layer}": "cpu" if layer < 5 else 0 for layer in range(28)})
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_7B, local_files_only=True, torch_dtype=torch.bfloat16,
            attn_implementation="eager", device_map=mapping,
        ).eval()
        model._observer_input_device = torch.device("cuda:0")
        return model, mapping
    return AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
    ).to("cuda").eval(), {"": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("small", "7b"))
    args = parser.parse_args()
    from mrun import outbox
    from retrieve_weights import manifest

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.monotonic()
    panel = json.loads(Path("generality-panel.json").read_text())
    model, mapping = load(args.mode)
    model.requires_grad_(False)
    stages = (("capital", 22),) if args.mode == "7b" else (
        ("capital", 16), ("capital", 25), ("currency", 22), ("language", 22), ("capital", 22))
    batch = 8 if args.mode == "7b" else 16
    measurements = {}
    fitted = None
    for relation, layer in stages:
        result, axes = assay(model, panel[relation], layer, batch)
        measurements[f"{relation}.L{layer}"] = result
        if relation == "capital" and layer == 22:
            fitted = axes
        print(f"{relation} L{layer}: {len(result['rows'])} prompts in {time.monotonic()-start:.1f}s",
              flush=True)
    city = identity(model, panel["capital"], panel["city_views"], 22, fitted)
    print(f"city identity: {len(city['rows'])} views in {time.monotonic()-start:.1f}s", flush=True)
    doc = {"schema": "mdb-observer-generality-v1", "responses": measurements, "city": city,
           "mode": args.mode, "device_map": mapping, "device": torch.cuda.get_device_name(),
           "dtype": str(model.dtype), "batch": batch, "elapsed_s": time.monotonic() - start}
    path = Path("generality-report.json.gz")
    path.write_bytes(gzip.compress(json.dumps(doc, allow_nan=False, separators=(",", ":")).encode(), mtime=0))
    outbox.put_file(path)
    if args.mode == "7b":
        Path("parameter-artifacts.json").write_text(json.dumps(manifest(MODEL_7B), sort_keys=True) + "\n")
    outbox.put_file("parameter-artifacts.json")


if __name__ == "__main__":
    main()
