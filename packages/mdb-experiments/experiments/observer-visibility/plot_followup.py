"""Plot the writer-weighted comparison and the path-integration convergence."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", type=Path)
    parser.add_argument("paths", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    curves = json.loads(args.writer.read_text())["rank_curve"]
    errors = json.loads(args.paths.read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.9), constrained_layout=True)
    navy, red, grey, teal = "#254563", "#b34f3b", "#6b7280", "#287f79"
    xs = np.arange(len(curves))
    for key, name, c, style in (
        ("native_full_rms", "Native full-dose shift", navy, "o-"),
        ("raw_norm", "Unweighted gradient", grey, "s--"),
        ("global_covariance_norm", "Pooled covariance", red, "D--"),
        ("fixed_receiver_writer_rms", "Writer prediction at fixed receiver", teal, "^-"),
        ("native_small_slope_rms", "Native 2.5%-dose slope", "#7155a0", "x:"),
    ):
        left.plot(xs, [r["fraction_of_rank0_rms"][key] for r in curves], style, color=c,
                  label=name, linewidth=1.7, markersize=5)
    left.set_title("Writer weighting across observer ranks", loc="left", fontweight="bold")
    left.set_xticks(xs, [r["rank"] for r in curves])
    left.set_ylabel("RMS relative to each series at rank 0")
    left.set_xlabel("Observer rank")
    left.axvline(xs[[r["rank"] for r in curves].index(19)], color="#b0b6bf", linewidth=1, linestyle=":")
    left.legend(frameon=False, fontsize=8)
    ints = ("initial-gradient", "4", "8", "16", "32")
    right.semilogy(range(len(ints)), [errors[k]["mae"] for k in ints], "o-", color=navy, label="Mean error")
    right.semilogy(range(len(ints)), [errors[k]["worst"] for k in ints], "s--", color=red, label="Worst error")
    right.set_xticks(range(len(ints)), ["Start grad.", "4", "8", "16", "32"])
    right.set_ylabel("Absolute full-dose margin error (logits)")
    right.set_xlabel("Starting derivative or Simpson intervals")
    right.set_title("Integration closes the full-dose gap", loc="left", fontweight="bold")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.20)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
