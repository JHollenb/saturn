"""Summarize the frozen layer, consumer, and city-identity transfer tests."""

import argparse
import gzip
import json
from pathlib import Path

from statistics import mean, median


def summarize(report):
    responses = {}
    for name, result in report["responses"].items():
        rows = result["rows"]
        ranks = {}
        for rank in result["ranks"]:
            cross = [r["outcome"][f"{rank}.cross"] for r in rows]
            same = [r["outcome"][f"{rank}.same"] for r in rows]
            gaps = [a[0] - b[0] for a, b in zip(cross, same)]
            ranks[rank] = {"cross_median": median(a[0] for a in cross),
                           "cross_mean": mean(a[0] for a in cross),
                           "same_median": median(a[0] for a in same),
                           "paired_median": median(gaps),
                           "paired_positive": sum(value > 0 for value in gaps),
                           "new_donor_winners": sum(r["baseline_winner"] != r["donor_answer"] and
                                                    a[1] == r["donor_answer"] for r, a in zip(rows, cross)),
                           "kernel_leakage_median": median(a[2] for a in cross),
                           "kernel_leakage_max": max(a[2] for a in cross)}
        responses[name] = {"n": len(rows), "countries": result["countries"],
                           "country_centroid_rank": result["countries"] - 1,
                           "native_selected_answer": sum(row["baseline_winner"] == row["answer"] for row in rows),
                           "ranks": ranks}

    city = {}
    data = report["city"]
    for view in ("paraphrase", "alternate-name"):
        rows = [r for r in data["rows"] if r["view"] == view]
        city[view] = {"n": len(rows), "unchanged_final_token": sum(r["lexical_final_token_same"] for r in rows),
                      "correct": {rank: sum(r["choices"][rank] == r["index"] for r in rows)
                                  for rank in rows[0]["choices"]}}
    return {"mode": report["mode"], "dtype": report["dtype"], "responses": responses,
            "city": city, "chance": 1 / data["gallery_per_country"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    with gzip.open(args.job / "raw/generality-report.json.gz", "rt") as handle:
        summary = summarize(json.load(handle))
    (args.job / "generality-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in summary["responses"].items():
        print(name, f"baseline {result['native_selected_answer']}/{result['n']}")
        for rank, metrics in result["ranks"].items():
            print(rank, *[round(metrics[k], 4) for k in ("cross_median", "same_median", "paired_median")])
    print("city", json.dumps(summary["city"]))


if __name__ == "__main__":
    main()
