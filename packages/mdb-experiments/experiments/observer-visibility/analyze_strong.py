"""Verify prospective records and plot Qwen's recovery and finite-dose curves."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def arms(rows, rank, name, field="delta"):
    return np.array([row["arms"][f"r{rank}.{name}"][field] for row in rows])


def null_draws(rows, rank, name):
    return np.array([
        [a["delta"] for k, a in row["arms"].items() if k.startswith(f"r{rank}.{name}_")]
        for row in rows
    ])


def distribution(x):
    return {"median": float(np.median(x)), "mean": float(np.mean(x)),
            "mean_abs": float(np.mean(np.abs(x))), "positive": int((x > 0).sum()),
            "n": int(x.size)}


def interval(x, rows):
    """Recipient-country bootstrap. Donor sharing makes this descriptive."""
    labels = np.array([row["item"]["country"] for row in rows])
    groups = np.array([x[labels == label].mean() for label in sorted(set(labels))])
    draws = np.random.default_rng(1978).choice(groups, size=(5000, len(groups)), replace=True)
    return np.quantile(draws.mean(axis=1), [0.025, 0.975]).tolist()


def agreement(predicted, native):
    return {"pearson_r": float(np.corrcoef(predicted, native)[0, 1]),
            "mae": float(np.abs(predicted - native).mean()),
            "rmse": float(np.sqrt(np.square(predicted - native).mean())),
            "median_abs_native": float(np.median(np.abs(native))),
            "same_sign": int((np.sign(native) == np.sign(predicted)).sum()),
            "n": int(native.size)}


def check_seals(report, ledger):
    sealed = {row["key"]: row["value"]["sha256"] for row in ledger
              if row["type"] == "prospective-gradient"}
    for label in ("pilot", "panel"):
        for index, row in enumerate(report[label]):
            pred = {key: arm["predicted"] for key, arm in row["arms"].items()}
            digest = hashlib.sha256(json.dumps(pred, sort_keys=True).encode()).hexdigest()
            assert digest == row["prediction_sha256"] == sealed[f"{label}.{index}"]
            assert row["arms"]["zero"]["delta"] == 0.0
            norm = row["rungs"]["3"]["cross_norm"]
            for arm, result in row["arms"].items():
                if arm.startswith(("r3.random_kernel_", "r3.random_subspace_")) or arm == "r3.same":
                    np.testing.assert_allclose(result["norm"], norm, atol=1e-6, rtol=1e-6)
                if arm.startswith("r3.random_kernel_") or arm in ("r3.cross", "r3.same", "r3.same_raw"):
                    assert result["observer_delta"] < 1e-4


def check_operand_recovery(report, operands, weights):
    """Rebuild every gradient split from checkpoint weights, source cells and routes."""
    p = operands["panel.routed_probabilities"].astype("float64")
    values = operands["panel.native_values"].astype("float64")
    writes = np.einsum("nh,hde,ne->nd", p, weights, values, optimize=True)
    data = report["panel"]
    countries = np.array([row["item"]["iso"] for row in data])
    folds = np.array([row["item"]["fold"] for row in data])
    labels = list(dict.fromkeys(countries))
    axes = []
    flat_weight = weights.transpose(1, 0, 2).reshape(weights.shape[1], -1)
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
        axes.append((u @ flat_weight).reshape(128, weights.shape[0], weights.shape[-1]))
    maximum_gain_error, maximum_prediction_error = 0.0, 0.0
    for i, row in enumerate(data):
        gradient = operands[f"panel.{i}.grad"].astype("float64")
        operator = np.einsum("h,rhe->re", p[i], axes[folds[i]])
        basis, _ = np.linalg.qr(operator.T, mode="reduced")
        donor = values[row["donor_index"]] - values[i]
        for rank in report["ranks"]:
            kernel = np.eye(len(gradient)) - basis[:, :rank] @ basis[:, :rank].T
            restricted = kernel @ gradient
            expected_gain = row["rungs"][str(rank)]["gain"]
            expected_change = row["arms"][f"r{rank}.cross"]["predicted"]
            gain_error = abs(np.linalg.norm(restricted) - expected_gain)
            prediction_error = abs(restricted @ donor - expected_change)
            maximum_gain_error = max(maximum_gain_error, float(gain_error))
            maximum_prediction_error = max(maximum_prediction_error, float(prediction_error))
    if maximum_gain_error > 1e-7 or maximum_prediction_error > 1e-6:
        raise ValueError("independent recovery reconstruction exceeds FP64 tolerance")
    return {"cases": len(data), "rungs_per_case": len(report["ranks"]),
            "max_gain_error": maximum_gain_error, "max_prediction_error": maximum_prediction_error}


def report_controls(rows):
    cross = arms(rows, 3, "cross")
    same = arms(rows, 3, "same")
    raw = arms(rows, 3, "same_raw")
    random = null_draws(rows, 3, "random_kernel")
    random_space = null_draws(rows, 3, "random_subspace")
    paired = cross - same
    answer_flips = sum(row["native_winner"] != row["alternate_answer"] and
                       row["arms"]["r3.cross"]["winner"] == row["alternate_answer"] for row in rows)
    return {
        "cross_country": distribution(cross), "same_country_norm_matched": distribution(same),
        "same_country_raw": distribution(raw), "random_in_observer_kernel": distribution(random),
        "random_in_independent_125d_subspace": distribution(random_space),
        "cross_minus_same": distribution(paired), "cross_minus_same_country_block_ci": interval(paired, rows),
        "cross_minus_random_kernel_mean": distribution(cross - random.mean(axis=1)),
        "cross_minus_independent_random_mean": distribution(cross - random_space.mean(axis=1)),
        "cross_larger_than_per_case_random_kernel_mean_abs": int((np.abs(cross) > np.abs(random).mean(axis=1)).sum()),
        "cross_larger_than_per_case_independent_random_mean_abs": int((np.abs(cross) > np.abs(random_space).mean(axis=1)).sum()),
        "cross_increased_winner_to_donor": answer_flips,
        "cross_median_norm": float(np.median(arms(rows, 3, "cross", "norm"))),
        "visible_median_norm": float(np.median(arms(rows, 3, "visible", "norm"))),
        "observer_leakage_max": float(arms(rows, 3, "cross", "observer_delta").max()),
    }


def summarize(report):
    output = {}
    for label in ("pilot", "panel"):
        rows = report[label]
        controls = report_controls(rows)
        native_correct = [row for row in rows if row["native_winner"] == row["item"]["answer"]]
        doses = {}
        for dose in report["doses"]:
            key = f"dose_{dose}"
            doses[str(dose)] = agreement(arms(rows, 3, key, "predicted"), arms(rows, 3, key))
        output[label] = {"n": len(rows), "native_correct": len(native_correct), "controls": controls,
                         "controls_native_correct": report_controls(native_correct) if native_correct else None,
                         "dose_prediction": doses,
                         "fraction_gain_rank_three": distribution(np.array([
                             row["rungs"]["3"]["gain"] / row["full_gradient_norm"] for row in rows]))}
    output["pilot"]["mdb_bit_exact"] = sum(row["mdb_native_logit_parity"] for row in report["pilot"])
    rows = report["panel"]
    gains = np.array([[row["rungs"][str(rank)]["gain"] / row["full_gradient_norm"]
                      for rank in report["ranks"]] for row in rows])
    assert (np.diff(gains, axis=-1) <= 1e-10).all()
    assert (gains[:, -1] == 0).all()
    output["curve"] = []
    for index, rank in enumerate(report["ranks"]):
        cross = arms(rows, rank, "cross")
        same = arms(rows, rank, "same")
        gain = gains[:, index]
        output["curve"].append({
            "rank": rank,
            "passive_correct": sum(row["passive"].get(str(rank)) == row["item"]["iso"] for row in rows),
            "median_gain_fraction": float(np.median(gain)),
            "gain_fraction_quartiles": np.quantile(gain, [0.25, 0.75]).tolist(),
            "median_cross_edit_norm": float(np.median(arms(rows, rank, "cross", "norm"))),
            "cross": distribution(cross), "same": distribution(same),
            "cross_ci": interval(cross, rows), "paired_cross_minus_same": distribution(cross - same),
            "paired_ci": interval(cross - same, rows),
            "n_sampled_nonzero_local_recovery": sum(row["rungs"][str(rank)]["local_recovery_rank"] for row in rows),
            "steepest_small_dose": (agreement(arms(rows, rank, "gradient_plus", "predicted"),
                                              arms(rows, rank, "gradient_plus")) if rank < 128 else None),
        })
    return output


def plot(summary, path):
    import matplotlib.pyplot as plt

    ranks = [row["rank"] for row in summary["curve"]]
    curve = summary["curve"]
    xx = np.arange(len(curve))
    navy, rust, grey = "#174866", "#b95331", "#566275"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.3, 7), sharex=True, constrained_layout=True)
    fig.suptitle("Qwen2.5-1.5B · visibility of the capital margin", fontsize=16, fontweight="bold")
    q = np.array([row["gain_fraction_quartiles"] for row in curve])
    ax1.plot(xx, [row["median_gain_fraction"] for row in curve], "o-", color=navy,
             label="Median fraction of local gradient in the kernel")
    ax1.fill_between(xx, q[:, 0], q[:, 1], color=navy, alpha=0.15, label="Prompt interquartile range")
    ax1.set_ylabel("Residual gradient norm / full norm")
    ax1.set_ylim(-0.04, 1.06)
    ax1.legend(loc="lower left", frameon=False)
    band = np.array([row["paired_ci"] for row in curve])
    ax2.plot(xx, [row["cross"]["mean"] for row in curve], "o-", color=navy, label="Cross-country kernel edit")
    ax2.plot(xx, [row["same"]["mean"] for row in curve], "s-", color=rust, label="Same-country edit, norm matched")
    ax2.plot(xx, [row["paired_cross_minus_same"]["mean"] for row in curve], "^-", color=grey,
             label="Paired difference")
    ax2.fill_between(xx, band[:, 0], band[:, 1], color=grey, alpha=0.15, label="Recipient-country bootstrap")
    ax2.axhline(0, color="#a6acb4", linewidth=0.8)
    ax2.set_ylabel("Mean native margin change (logits)")
    ax2.set_xlabel("Nested observer rank")
    ax2.set_xticks(xx, ranks)
    ax2.legend(frameon=False, fontsize=9)
    for ax in (ax1, ax2):
        tick = ranks.index(19)
        ax.axvline(tick, color="#a6acb4", linestyle=":", linewidth=1)
        ax.grid(axis="y", alpha=0.20)
        ax.spines[["top", "right"]].set_visible(False)
    ax1.text(ranks.index(19) + 0.12, 0.83, "19 country-centroid axes, then residual PCA",
             color=grey, fontsize=9, ha="left")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--weight-bytes", type=Path, help="exact archived L22 output tensor bytes")
    args = parser.parse_args()
    root = args.job
    with gzip.open(root / "raw/strong-report.json.gz", "rt") as contents:
        report = json.load(contents)
    ledger = [json.loads(line) for line in (root / "published-rows.jsonl").read_text().splitlines()]
    check_seals(report, ledger)
    summary = summarize(report)
    if args.weight_bytes:
        from analyze import reconstruct_weights

        weights = reconstruct_weights(args.weight_bytes, root / "raw/parameter-artifacts.json",
                                      report["layer"], report["kv_group"])
        with np.load(root / "raw/strong-operands.npz") as operands:
            summary["operand_reconstruction"] = check_operand_recovery(report, operands, weights)
    (root / "strong-analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(summary, root / "visibility-rank-ladder.png")
    print("verified prospective seals, matched norms, null leakage and nested recovery")


if __name__ == "__main__":
    main()
