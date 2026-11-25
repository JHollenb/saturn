"""Reconstruct the held-out observer ladder and test writer-weighted local recovery."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from analyze import reconstruct_weights


def recovery_geometry(report, operands, weights):
    """Recreate the original exact operators from archival state and model bytes."""
    records = report["panel"]
    p = operands["panel.routed_probabilities"].astype("float64")
    values = operands["panel.native_values"].astype("float64")
    gradients = np.stack([operands[f"panel.{i}.grad"] for i in range(len(records))]).astype("float64")
    writes = np.einsum("nh,hde,ne->nd", p, weights, values, optimize=True)
    countries = np.array([row["item"]["iso"] for row in records])
    folds = np.array([row["item"]["fold"] for row in records])
    labels = list(dict.fromkeys(countries))
    weight = weights.transpose(1, 0, 2).reshape(weights.shape[1], -1)
    axes = {}
    for held in sorted(set(folds)):
        train = folds != held
        centroids = np.stack([writes[train & (countries == label)].mean(0) for label in labels])
        _, _, between = np.linalg.svd(centroids - centroids.mean(0), full_matrices=False)
        between = between[:len(labels) - 1]
        residual = writes[train].copy()
        for i, label in enumerate(labels):
            residual[countries[train] == label] -= centroids[i]
        residual -= residual @ between.T @ between
        _, _, within = np.linalg.svd(residual, full_matrices=False)
        u = np.concatenate([between, within[:128 - len(between)]])
        axes[held] = (u @ weight).reshape(128, weights.shape[0], weights.shape[-1])
    ranks = report["ranks"]
    hidden = np.empty((len(records), len(ranks), 128))
    kernel_edits = np.empty((len(records), 128))
    for idx in range(len(records)):
        op = np.einsum("h,rhe->re", p[idx], axes[folds[idx]])
        v, _ = np.linalg.qr(op.T, mode="reduced")
        donor = values[records[idx]["donor_index"]] - values[idx]
        for j, rank in enumerate(ranks):
            basis = v[:, :rank]
            hidden[idx, j] = gradients[idx] - basis @ (basis.T @ gradients[idx])
            if rank == 3:
                kernel_edits[idx] = donor - basis @ (basis.T @ donor)
    return values, hidden, countries, folds, kernel_edits


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def conditional_parts(source, target):
    """Moments of a uniformly sampled training donor minus a training recipient."""
    a, b = source.mean(0), target.mean(0)
    ac, bc = source - a, target - b
    cov = ac.T @ ac / len(source) + bc.T @ bc / len(target)
    return b - a, cov


def analyze(report, geometry):
    values, hidden, countries, folds, _ = geometry
    ranks = report["ranks"]
    donor_indices = np.array([row["donor_index"] for row in report["panel"]])
    edits = values[donor_indices] - values
    empirical, small_dose, json_rows = [], [], []
    for i, row in enumerate(report["panel"]):
        train = folds != folds[i]
        group_a = values[train & (countries == countries[i])]
        group_b = values[train & (countries == countries[donor_indices[i]])]
        centered_mean, conditional_cov = conditional_parts(group_a, group_b)
        # The unconditional writer samples an ordered pair of distinct classes.
        # For a balanced panel of C countries this covariance has a closed form.
        by_class = np.stack([values[train & (countries == label)] for label in dict.fromkeys(countries)])
        means = by_class.mean(1)
        centered = means - means.mean(0)
        residual = (by_class - means[:, None, :]).reshape(-1, values.shape[-1])
        global_cov = 2 * (centered.T @ centered / (len(means) - 1) +
                          residual.T @ residual / len(residual))
        j = hidden[i]
        pair_mean = j @ centered_mean
        centered_variance = np.einsum("ri,ij,rj->r", j, conditional_cov, j)
        global_variance = np.einsum("ri,ij,rj->r", j, global_cov, j)
        actual_linear = j @ edits[i]
        direct_product = (group_b[:, None, :] - group_a[None, :, :]).reshape(-1, values.shape[-1]) @ j.T
        writer_rms = np.sqrt(np.maximum(0, centered_variance + pair_mean**2))
        np.testing.assert_allclose(writer_rms, np.sqrt(np.mean(direct_product**2, axis=0)), atol=1e-12)
        fixed_receiver = (group_b - values[i]) @ j.T
        np.testing.assert_allclose(actual_linear,
            [row["arms"][f"r{rank}.cross"]["predicted"] for rank in ranks], atol=1e-10)
        empirical.append([row["arms"][f"r{rank}.cross"]["delta"] for rank in ranks])
        small_dose.append([row["arms"][f"r{rank}.cross_small"]["delta"] / 0.025 for rank in ranks])
        json_rows.append({
            "descriptor": row["item"]["descriptor"], "fold": int(folds[i]),
            "recipient": countries[i], "donor": countries[donor_indices[i]],
            "raw_norm": np.linalg.norm(j, axis=1).tolist(),
            "global_covariance_norm": np.sqrt(np.maximum(0, global_variance)).tolist(),
            "pair_centered_covariance_norm": np.sqrt(np.maximum(0, centered_variance)).tolist(),
            "pair_writer_rms": writer_rms.tolist(),
            "pair_mean_prediction": pair_mean.tolist(),
            "fixed_receiver_writer_rms": np.sqrt(np.mean(fixed_receiver**2, axis=0)).tolist(),
            "fixed_receiver_mean_prediction": fixed_receiver.mean(0).tolist(),
            "heldout_linear_prediction": actual_linear.tolist(),
        })
    native = np.array(empirical)
    native_small = np.array(small_dose)
    lines = []
    stats = ("raw_norm", "global_covariance_norm", "pair_centered_covariance_norm",
             "pair_writer_rms", "pair_mean_prediction", "fixed_receiver_writer_rms",
             "fixed_receiver_mean_prediction", "heldout_linear_prediction")
    for idx, rank in enumerate(ranks):
        curve = {key: rms(np.array([row[key][idx] for row in json_rows])) for key in stats}
        curve.update({"rank": rank, "native_full_rms": rms(native[:, idx]),
                      "native_small_slope_rms": rms(native_small[:, idx]),
                      "native_full_mean": float(native[:, idx].mean())})
        lines.append(curve)
    for curve in lines:
        curve["fraction_of_rank0_rms"] = {key: curve[key] / lines[0][key]
                                          for key in (*stats, "native_full_rms", "native_small_slope_rms")}
    return {"rank_curve": lines, "rows": json_rows, "verification": "exact training-product RMS closure",
            "n": len(json_rows), "folds": len(set(folds))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("weight_bytes", type=Path)
    args = parser.parse_args()
    raw = args.job / "raw"
    with gzip.open(raw / "strong-report.json.gz", "rt") as src:
        report = json.load(src)
    weights = reconstruct_weights(args.weight_bytes, raw / "parameter-artifacts.json",
                                  report["layer"], report["kv_group"])
    with np.load(raw / "strong-operands.npz") as operands:
        geometry = recovery_geometry(report, operands, weights)
        result = analyze(report, geometry)
        path = args.job / "rank3-edit-paths.npz"
        if path.exists():
            with np.load(path) as saved:
                np.testing.assert_array_equal(saved["delta"], geometry[-1])
                np.testing.assert_array_equal(saved["base"], geometry[0])
        else:
            np.savez_compressed(path, delta=geometry[-1], base=geometry[0].astype("float32"))
    (args.job / "writer-recovery.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["rank_curve"]:
        print(row["rank"], " ".join(f"{key}={value:.4f}" for key, value in
                                    row["fraction_of_rank0_rms"].items()))


if __name__ == "__main__":
    main()
