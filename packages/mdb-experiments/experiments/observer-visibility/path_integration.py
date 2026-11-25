"""Measure the native margin derivative along the rank-three donor edit path."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from strong_worker import Checkpoint, load_model


GRID = np.linspace(0, 1, 33)
STRIDES = (8, 4, 2, 1)
BATCH = 16


def simpson(samples):
    intervals = len(samples) - 1
    assert intervals % 2 == 0
    return float((samples[0] + samples[-1] + 4 * samples[1:-1:2].sum() +
                  2 * samples[2:-1:2].sum()) / (3 * intervals))


def evaluate(cp, item, alternate, delta):
    value = cp.value.detach().cpu().double().numpy()
    margins, slopes = [], []
    for start in range(0, len(GRID), BATCH):
        t = GRID[start:start + BATCH]
        padded = np.pad(t, (0, BATCH - len(t)), mode="edge")
        points = value + padded[:, None] * delta
        with torch.enable_grad():
            coordinates = torch.tensor(points, device=cp.value.device, dtype=cp.value.dtype,
                                       requires_grad=True)
            logits, _ = cp.logits(coordinates)
            margin = logits[:, alternate].double() - logits[:, item["answer"]].double()
            gradient, = torch.autograd.grad(margin.sum(), coordinates)
        slopes.extend((gradient.detach().cpu().double().numpy() @ delta)[:len(t)].tolist())
        margins.extend(margin.detach().cpu().tolist()[:len(t)])
    derivative = np.array(slopes)
    native = float(margins[-1] - margins[0])
    integrals = {str((len(GRID) - 1) // stride): simpson(derivative[::stride]) for stride in STRIDES}
    return {"t0_linear": slopes[0], "native_endpoint_change": native,
            "margin_path": margins, "directional_derivative_path": slopes, "integrals": integrals,
            "max_adjacent_derivative_step": float(np.abs(np.diff(derivative)).max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    tick = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(args.tiny).requires_grad_(False)
    if args.tiny:
        item = {"token_ids": [1, 5, 9, 3], "answer": 4}
        trial = evaluate(Checkpoint(model, item["token_ids"], 1, 0, 0), item, 6,
                         np.random.default_rng(13).normal(size=8))
        assert abs(trial["integrals"]["32"] - trial["native_endpoint_change"]) < 1e-6
        print("tiny directional path and native endpoint agree")
        return
    from mrun import outbox

    spec = json.loads(Path("path-spec.json").read_text())
    with np.load("rank3-edit-paths.npz") as data:
        base = data["base"]
        paths = data["delta"]
    rows = []
    for i, row in enumerate(spec):
        item = row["item"]
        cp = Checkpoint(model, item["token_ids"], item["descriptor_row"])
        if not np.array_equal(cp.value.cpu().numpy(), base[i]):
            raise RuntimeError("rank-three path begins at a different cached value")
        trial = evaluate(cp, item, row["alternate_answer"], paths[i])
        trial.update({"descriptor": item["descriptor"], "fold": item["fold"],
                      "archival_endpoint_change": row["full_kernel_delta"],
                      "archival_start_derivative": row["start_derivative"]})
        rows.append(trial)
        if (i + 1) % 20 == 0:
            print(f"{i+1}/{len(spec)} integrated", flush=True)
    outbox.report({"schema": "mdb-rank3-path-integration-v1", "grid": GRID.tolist(),
                   "n": len(rows), "rows": rows, "elapsed_seconds": time.monotonic() - tick})
    outbox.put_file("parameter-artifacts.json")


if __name__ == "__main__":
    main()
