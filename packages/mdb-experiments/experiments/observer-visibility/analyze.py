"""Audit the archived observer operands and summarize native answer effects."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np
from safetensors.numpy import load_file


def reconstruct_weights(path, artifact_path, layer, group):
    name = f"model.layers.{layer}.self_attn.o_proj.weight"
    entry = json.loads(artifact_path.read_text())["tensors"][name]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError("attention projection bytes differ from the checkpoint manifest")
    header = entry["header"]
    match header["dtype"]:
        case "BF16":
            weight = (np.frombuffer(data, dtype="<u2").astype("<u4") << 16).view("<f4")
        case "F16":
            weight = np.frombuffer(data, dtype="<f2")
        case "F32":
            weight = np.frombuffer(data, dtype="<f4")
        case other:
            raise ValueError(f"unsupported archive dtype {other}")
    # Bound by the Qwen2.5-1.5B specimen and its native 12-query / 2-KV geometry.
    weight = weight.reshape(*header["shape"]).astype("float64")
    return weight.reshape(weight.shape[0], 12, 128).transpose(1, 0, 2)[group * 6:(group + 1) * 6]


def audit(record, operands, weights=None):
    readout = operands["fit.readout"]
    center = operands["fit.center"]
    coordinates = operands["fit.centroids"]
    classes = record["classes"]
    means = np.stack([
        np.stack([operands[f"development.{i}.source_write"]
                  for i, case in enumerate(record["development"])
                  if case["item"]["country"] == country]).mean(axis=0)
        for country in classes
    ])
    np.testing.assert_allclose(center, means.mean(axis=0), atol=1e-12)
    np.testing.assert_allclose(coordinates, (means - center) @ readout.T, atol=1e-12)
    np.testing.assert_allclose(readout @ readout.T, np.eye(len(readout)), atol=1e-12)
    np.testing.assert_allclose(coordinates @ readout, means - center, atol=1e-12)

    rows = []
    for index, case in enumerate(record["rows"]):
        prefix = f"case.{index}."
        snapshots = {key.removeprefix(prefix): data for key, data in operands.items()
                     if key.startswith(prefix)}
        operator = snapshots["response"]
        _, singular, vh = np.linalg.svd(operator, full_matrices=False)
        np.testing.assert_allclose(singular, case["singular_values"], atol=1e-12)
        rank = int((singular > np.finfo(operator.dtype).eps * max(operator.shape) * singular[0]).sum())
        assert rank == case["rank_through_projected_write"]
        native_write = snapshots["native.o"].astype("float64")
        base_value = snapshots["native.v"].astype("float64")
        if weights is not None:
            row = case["item"]["descriptor_row"]
            group = record["kv_group"]
            probs = snapshots["native.p"][group * 6:(group + 1) * 6, row]
            source_map = np.einsum("h,hde->de", probs, weights)
            np.testing.assert_allclose(operator, readout @ source_map, atol=1e-12)
            passive = operator @ base_value - readout @ center
            np.testing.assert_allclose(passive, snapshots["passive_coordinates"], atol=1e-12)
        passive = snapshots["passive_coordinates"]
        distances = np.linalg.norm(coordinates - passive, axis=1)
        assert classes[int(distances.argmin())] == case["predicted_country"]
        indices = [classes.index(case["alternate_country"]), classes.index(case["item"]["country"])]
        readouts = {}
        margins = {}
        for label, arm in case["arms"].items():
            np.testing.assert_array_equal(snapshots[f"{label}.p"], snapshots["native.p"])
            applied = snapshots[f"{label}.v"].astype("float64") - base_value
            actual = readout @ (snapshots[f"{label}.o"].astype("float64") - native_write)
            np.testing.assert_allclose(operator @ applied, arm["predicted_change"], atol=1e-12)
            np.testing.assert_allclose(actual, arm["projected_change"], atol=1e-12)
            c = snapshots[f"{label}.candidate_logits"].astype("float64")
            assert float(c[indices[0]] - c[indices[1]]) == arm["margin"]
            readouts[label] = float(np.linalg.norm(actual))
            margins[label] = arm["margin"] - case["arms"]["native"]["margin"]
        donor_delta = snapshots["full.v"].astype("float64") - base_value
        expected_visible = vh[:rank].T @ (vh[:rank] @ donor_delta)
        np.testing.assert_array_equal((base_value + expected_visible).astype("float32"), snapshots["visible.v"])
        np.testing.assert_array_equal((base_value + donor_delta - expected_visible).astype("float32"),
                                      snapshots["complement.v"])
        np.testing.assert_array_equal(snapshots["native.v"], snapshots["reinstall.v"])
        np.testing.assert_array_equal(snapshots["native.o"], snapshots["reinstall.o"])
        np.testing.assert_array_equal(snapshots["native.candidate_logits"], snapshots["reinstall.candidate_logits"])
        assert case["verified_replay"] and case["verified_reinstall"]
        answer = case["item"]["answer"]
        donor = case["alternate_answer"]
        rows.append({
            "descriptor": case["item"]["descriptor"],
            "country": case["item"]["country"],
            "passive_prediction": case["predicted_country"],
            "rank": rank,
            "native_correct": case["arms"]["native"]["greedy_ids"][0] == answer,
            "native_answer": case["arms"]["native"]["greedy_text"],
            "receiver_winner_retained_by_same_country": (
                case["arms"]["same_country"]["greedy_ids"][0] == case["arms"]["native"]["greedy_ids"][0]
            ),
            "donor_wins": {label: arm["greedy_ids"][0] == donor for label, arm in case["arms"].items()},
            "effects": margins,
            "readout_change_norm": readouts,
            "readout_prediction_max_error": max(arm["projection_error"] for arm in case["arms"].values()),
            "visible_fraction_of_edit_norm": case["visible_donor_norm"] / case["full_donor_norm"],
            "complement_signed_margin_response": (
                margins["complement_plus"] - margins["complement_minus"]
            ) / (2 * record["complement_dose"]),
        })
    labels = ["full", "visible", "complement", "norm_matched", "same_country"]
    return {
        "schema": "mdb-observer-visibility-analysis-v1", "n": len(rows),
        "native_correct": sum(row["native_correct"] for row in rows),
        "passive_correct": sum(row["country"] == row["passive_prediction"] for row in rows),
        "retained_by_same_country": sum(row["receiver_winner_retained_by_same_country"] for row in rows),
        "target_wins": {label: sum(row["donor_wins"][label] for row in rows) for label in labels},
        "target_wins_on_correct_baselines": {
            label: sum(row["donor_wins"][label] and row["native_correct"] for row in rows)
            for label in labels
        },
        "median_margin_delta": {label: median(row["effects"][label] for row in rows) for label in labels},
        "median_readout_change_norm": {label: median(row["readout_change_norm"][label] for row in rows)
                                       for label in labels},
        "max_native_projection_error": max(row["readout_prediction_max_error"] for row in rows),
        "native_fixed_weights_and_exact_reinstall": len(rows),
        "checkpoint_projection_reconstructed": weights is not None,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--weight-bytes", type=Path)
    args = parser.parse_args()
    root = args.directory
    record = json.loads((root / "report.json").read_text())
    weights = None
    if args.weight_bytes is not None:
        weights = reconstruct_weights(args.weight_bytes, root / "parameter-artifacts.json",
                                      record["layer"], record["kv_group"])
    result = audit(record, load_file(root / "observer-operands.safetensors"), weights)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
