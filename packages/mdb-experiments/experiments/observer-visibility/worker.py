"""Measure the visibility of a Qwen country-bridge value through native MDB."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import mdb
import torch
from mdb.analysis.subspace import subspace_binding
from mdb.engine.run import tensor_digest
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version


CHECKPOINT = Path("/data/a/llm-models/Qwen2.5-1.5B")
PREFIX = (
    "Answer with the city.\n"
    "The capital of the country whose currency is the zloty is Warsaw.\n"
    "The capital of the country where Sibelius was born is Helsinki.\n"
)
TEMPLATES = {
    "currency": "The capital of the country whose currency is the {d} is",
    "person": "The capital of the country where {d} was born is",
}
# Each line gives a class, two development descriptors, and two fresh descriptors.
PANEL = (
    ("Japan", "Tokyo", (("currency", "yen"), ("person", "Hokusai")), ("Hayao Miyazaki", "Akira Kurosawa")),
    ("France", "Paris", (("person", "Victor Hugo"), ("person", "Molière")), ("Claude Monet", "Édith Piaf")),
    ("Russia", "Moscow", (("currency", "ruble"), ("person", "Tolstoy")), ("Dostoevsky", "Tchaikovsky")),
    ("China", "Beijing", (("currency", "yuan"), ("person", "Confucius")), ("Laozi", "Sun Tzu")),
)
DOSE = 0.25


def prompt_item(tokenizer, country, capital, family, descriptor):
    template = TEMPLATES[family]
    prompt = PREFIX + template.format(d=descriptor)
    encoding = tokenizer(prompt, add_special_tokens=False, return_offsets_mapping=True)
    start = len(PREFIX) + template.index("{d}")
    end = start + len(descriptor)
    row = max(i for i, (a, b) in enumerate(encoding.offset_mapping) if a < end and b > start)
    answer = tokenizer.encode(" " + capital, add_special_tokens=False)
    if len(answer) != 1:
        raise ValueError(f"{capital} is not a single token")
    if row >= len(encoding.input_ids) - 1 or country.casefold() in prompt.casefold():
        raise ValueError(f"invalid descriptor/bridge boundary for {descriptor}")
    return {"descriptor": descriptor, "country": country, "capital": capital, "answer": answer[0],
            "token_ids": encoding.input_ids, "descriptor_row": row, "prompt": prompt}


def capture(run, layer, group, row, continuation=False):
    run.until(f"L{layer}.o")
    # At o the pending cell write is visible to this reader. Read the effective
    # cells before committing the layer, and record the actual native weights.
    p = run.read(f"L{layer}.p").detach().cpu().clone().squeeze(0).squeeze(1)
    output = run.read().detach().cpu().clone().flatten()
    value = run.read_cache(layer, "v")[0, group, row].detach().cpu().clone()
    key = run.read_cache(layer, "k")[0, group, row].detach().cpu().clone()
    run.until("logits")
    logits = run.read().detach().cpu().clone().flatten()
    greedy = [int(logits.argmax())]
    if continuation:
        run.step("token")
        run.until("logits")
        greedy.append(int(run.read().argmax()))
    return {"p": p, "o": output, "v": value, "k": key, "logits": logits, "greedy": greedy}


def response(weight_blocks, group_heads, probabilities, row):
    """The derivative of the attention output in one value cell, at fixed routing."""
    return torch.einsum("h,hde->de", probabilities[group_heads, row].double(),
                        weight_blocks[group_heads])


def fit_readout(writes, classes):
    centroids = torch.stack([torch.stack(writes[country]).mean(0) for country in classes])
    center = centroids.mean(0)
    _, _, vh = torch.linalg.svd(centroids - center, full_matrices=False)
    readout = vh[:len(classes) - 1]
    return readout, center, (centroids - center) @ readout.T


def projected_cell(visible_map, delta, layer, group, row):
    _, singular, vh = torch.linalg.svd(visible_map, full_matrices=False)
    # Relative SVD resolution of the exact float64 operator. Native rounding
    # and the observed projected residual are reported separately.
    svd_resolution = torch.finfo(visible_map.dtype).eps * max(visible_map.shape) * singular[0]
    rank = int((singular > svd_resolution).sum())
    if rank == 0:
        return torch.zeros_like(delta), singular, 0
    binding = subspace_binding("country-readout", layer, group, vh[:rank].T,
                               authority="derived-local", orthonormalize=False).bound(row)
    basis = binding.basis
    return basis @ (basis.T @ delta), singular, rank


def run_case(dbg, item, donors, readout, center, centroids, classes, weights, layer, group,
             answers, seed):
    idx = item["descriptor_row"]
    run = dbg.run(item["token_ids"], lookahead="layer")
    run.until(f"L{layer}.h")
    parent = run.checkpoint()
    base = capture(run, layer, group, idx, continuation=True)
    group_heads = [h for h in range(dbg.adapter.num_heads)
                   if h // (dbg.adapter.num_heads // dbg.adapter.num_kv_heads) == group]
    operator = response(weights, group_heads, base["p"], idx)
    observed_map = readout @ operator
    source = operator @ base["v"].double()
    coordinates = readout @ (source - center)
    distances = torch.linalg.vector_norm(centroids - coordinates, dim=1)
    predicted_country = classes[int(distances.argmin())]

    alternate, same = donors
    baseline = base["v"].double()
    delta = alternate["value"].double() - baseline
    visible, singular, rank = projected_cell(observed_map, delta, layer, group, idx)
    hidden = delta - visible
    generator = torch.Generator().manual_seed(seed)
    random = torch.randn(delta.shape, generator=generator, dtype=delta.dtype)
    random = random * (visible.norm() / random.norm())
    interventions = {
        "full": delta,
        "visible": visible,
        "complement": hidden,
        "complement_plus": DOSE * hidden,
        "complement_minus": -DOSE * hidden,
        "norm_matched": random,
        "same_country": same["value"].double() - baseline,
        "reinstall": torch.zeros_like(delta),
    }
    arrays = {"response": observed_map, "passive_coordinates": coordinates}
    results = {}
    target = alternate["answer"]
    original = item["answer"]
    candidate_tokens = list(answers.values())
    for label in ("native", *interventions):
        row = base
        if label != "native":
            run.restore(parent)
            replacement = (baseline + interventions[label]).to(base["v"].dtype)
            if label in ("full", "same_country", "reinstall"):
                replacement = {"full": alternate["value"], "same_country": same["value"],
                               "reinstall": base["v"]}[label]
            run.set_cell(layer, "v", replacement.reshape(1, 1, 1, -1), rows=[idx], kv=[group])
            row = capture(run, layer, group, idx,
                          continuation=label in ("full", "visible", "complement", "reinstall"))
            if not torch.equal(row["v"], replacement):
                raise RuntimeError(f"{label}: effective value did not match the replacement")
        if not torch.equal(row["k"], base["k"]) or not torch.equal(row["p"], base["p"]):
            raise RuntimeError(f"{label}: value-only edit changed the fixed reader's route")

        applied = row["v"].double() - baseline
        native_change = readout @ (row["o"].double() - base["o"].double())
        predicted_change = observed_map @ applied
        logits = row["logits"].double()
        top = logits.topk(3)
        arrays.update({f"{label}.{key}": row[key] for key in ("v", "p", "o")})
        arrays[f"{label}.candidate_logits"] = row["logits"][candidate_tokens]
        arrays[f"{label}.top_logits"] = top.values.float()
        results[label] = {
            "projected_change": native_change.tolist(),
            "predicted_change": predicted_change.tolist(),
            "projection_error": float((native_change - predicted_change).norm()),
            "edit_norm": float(applied.norm()),
            "margin": float(logits[target] - logits[original]),
            "capital_logits": {country: float(logits[token]) for country, token in answers.items()},
            "greedy_ids": row["greedy"], "greedy_text": dbg.tokenizer.decode(row["greedy"]),
            "top_ids": top.indices.tolist(),
            "logits_sha256": tensor_digest(row["logits"]),
        }

    run.restore(parent)
    replay = capture(run, layer, group, idx, continuation=True)
    exact_replay = all(torch.equal(base[key], replay[key]) for key in ("v", "p", "o", "k", "logits"))
    exact_reinstall = results["native"]["logits_sha256"] == results["reinstall"]["logits_sha256"]
    if not (exact_replay and exact_reinstall and replay["greedy"] == base["greedy"] ==
            results["reinstall"]["greedy_ids"]):
        raise RuntimeError("parent restore or original-value reinstall changed the native continuation")
    run.restore(parent)
    return {
        "item": item, "parent": parent, "alternate": alternate["descriptor"],
        "alternate_country": alternate["country"], "alternate_answer": target,
        "same_country_donor": same["descriptor"], "key_sha256": tensor_digest(base["k"]),
        "attention_sha256": tensor_digest(base["p"]), "rank_through_attention_weights": 0,
        "rank_through_projected_write": rank, "singular_values": singular.tolist(),
        "predicted_country": predicted_country, "passive_distances": distances.tolist(),
        "full_donor_norm": float(delta.norm()), "visible_donor_norm": float(visible.norm()),
        "complement_donor_norm": float(hidden.norm()),
        "complement_directional_margin_slope": (
            results["complement_plus"]["margin"] - results["complement_minus"]["margin"]
        ) / (2 * DOSE),
        "verified_replay": exact_replay, "verified_reinstall": exact_reinstall, "arms": results,
    }, arrays


def assay(dbg, development, heldout, layer, group, started):
    classes = list(development)
    answers = {country: development[country][0]["answer"] for country in classes}
    if len(set(answers.values())) != len(classes):
        raise ValueError("capital token collision")
    adapter = dbg.adapter
    weights = dbg.model.model.layers[layer].self_attn.o_proj.weight.detach().cpu().double()
    weights = weights.reshape(weights.shape[0], adapter.num_heads, adapter.head_dim).permute(1, 0, 2)
    heads = [h for h in range(adapter.num_heads)
             if h // (adapter.num_heads // adapter.num_kv_heads) == group]
    sources = {}
    writes = {country: [] for country in classes}
    arrays = {}
    development_rows = []
    for split, panel in (("development", development), ("heldout", heldout)):
        for country, items in panel.items():
            for item in items:
                run = dbg.run(item["token_ids"], lookahead="layer")
                snap = capture(run, layer, group, item["descriptor_row"])
                sources[item["descriptor"]] = snap["v"]
                if split == "development":
                    op = response(weights, heads, snap["p"], item["descriptor_row"])
                    write = op @ snap["v"].double()
                    writes[country].append(write)
                    index = len(development_rows)
                    arrays[f"development.{index}.source_write"] = write
                    development_rows.append({"item": item, "greedy_ids": snap["greedy"]})
    readout, center, centroids = fit_readout(writes, classes)
    arrays.update({"fit.readout": readout, "fit.center": center, "fit.centroids": centroids})
    rows = []
    for index, country in enumerate(classes):
        other = classes[(index + 1) % len(classes)]
        for slot, item in enumerate(heldout[country]):
            alternate = heldout[other][slot]
            same = development[country][0]
            donors = tuple({**entry, "value": sources[entry["descriptor"]]} for entry in (alternate, same))
            case, tensors = run_case(dbg, item, donors, readout, center, centroids, classes,
                                     weights, layer, group, answers, 20261124 + len(rows))
            arrays.update({f"case.{len(rows)}.{name}": value.contiguous() for name, value in tensors.items()})
            rows.append(case)
            print(f"{item['descriptor']}: native={case['arms']['native']['greedy_text']!r}, "
                  f"full={case['arms']['full']['greedy_text']!r}, "
                  f"visible={case['arms']['visible']['greedy_text']!r}, "
                  f"complement={case['arms']['complement']['greedy_text']!r}; "
                  f"elapsed={time.monotonic() - started:.1f}s", flush=True)
    return {"layer": layer, "kv_group": group, "classes": classes, "capital_tokens": answers,
            "development": development_rows, "rows": rows, "complement_dose": DOSE}, arrays


def save_operands(arrays, path):
    save_file({name: tensor.contiguous() for name, tensor in arrays.items()}, path)


def verify_live_reader(dbg):
    from live_read import CountryReadout
    from mrun import outbox
    from safetensors.torch import load_file

    prior = json.loads(Path("reference-report.json").read_text())
    tensors = load_file("reference-observer-operands.safetensors")
    sensor = CountryReadout(prior, tensors["fit.readout"], tensors["fit.center"], tensors["fit.centroids"])
    rows = []
    for index, case in enumerate(prior["rows"]):
        item = case["item"]
        reader_row = len(item["token_ids"]) - 1
        run = dbg.run(item["token_ids"], lookahead="none")
        run.until(f"t{reader_row}.L{sensor.layer}.p")
        parent = run.checkpoint()
        result = sensor.read(run, reader_row, item["descriptor_row"])
        unchanged = parent == run.checkpoint()
        expected = tensors[f"case.{index}.passive_coordinates"]
        error = (torch.tensor(result["coordinates"], dtype=torch.float64) - expected).abs().max().item()
        if not unchanged or result["country"] != case["predicted_country"] or error > 1e-12:
            raise RuntimeError(f"live read disagreed with the sealed operands for {item['descriptor']}")
        run.until("logits")
        rows.append({**result, "descriptor": item["descriptor"], "cut": parent["cut"],
                     "cut_unchanged": unchanged, "max_abs_coordinate_error": error,
                     "native_logits_match": tensor_digest(run.read().cpu().flatten()) ==
                     case["arms"]["native"]["logits_sha256"]})
        print(f"{item['descriptor']}: {result['country']} at {result['reader']}; "
              f"coordinate error {error:.2g}", flush=True)
    outbox.report({"schema": "mdb-live-country-read-verification-v1", "rows": rows,
                   "model_identity": dbg.adapter.model_identity})
    # The live replay refers to the same archived checkpoint without rereading
    # and hashing all the weights a second time.
    outbox.put_file("parameter-artifacts.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="exercise the same assay on random CPU Qwen2")
    parser.add_argument("--near-reserve", action="store_true",
                        help="require 5 GB reserve plus the output budget in measured free bytes")
    parser.add_argument("--verify-live", action="store_true",
                        help="read the frozen observer at its native attention stop on the archived panel")
    args = parser.parse_args()
    started = time.monotonic()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.tiny:
        torch.set_num_threads(1)
        dbg = mdb.open_tiny("qwen2", dtype="fp32", project=False)

        class TinyDecoder:
            @staticmethod
            def decode(ids):
                return str(ids)

        dbg.tokenizer = TinyDecoder()
        layer, group = 0, 0
        dev = {}
        test = {}
        for index, country in enumerate(("A", "B", "C", "D")):
            for split, offset in ((dev, 0), (test, 2)):
                split[country] = [{"descriptor": f"{country}{n}", "answer": index + 10,
                                   "country": country, "descriptor_row": 1,
                                   "token_ids": [1, 2 + index * 4 + n, 29, 30]}
                                  for n in range(offset, offset + 2)]
    else:
        if args.near_reserve:
            free = shutil.disk_usage(CHECKPOINT).free
            # The read-only replay publishes only a small JSON report and the
            # already present checkpoint manifest, without a new tensor bundle.
            headroom = 4_000_000 if args.verify_live else 16_000_000
            print(f"checkpoint mount has {free:,} bytes free before model load", flush=True)
            if free < 5_000_000_000 + headroom:
                raise RuntimeError("insufficient byte headroom above the model-mount reserve")
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            CHECKPOINT, local_files_only=True, dtype=torch.float32, attn_implementation="eager",
        ).to("cuda").eval()
        dbg = mdb.attach(model, tokenizer, project=False)
        if args.verify_live:
            verify_live_reader(dbg)
            return
        layer, group = 22, 1
        dev = {}
        test = {}
        for country, capital, development, heldout in PANEL:
            dev[country] = [prompt_item(tokenizer, country, capital, family, descriptor)
                            for family, descriptor in development]
            test[country] = [prompt_item(tokenizer, country, capital, "person", descriptor)
                             for descriptor in heldout]
    report, arrays = assay(dbg, dev, test, layer, group, started)
    report.update({"schema": "mdb-observer-visibility-v1", "checkpoint": str(CHECKPOINT),
                   "model_identity": dbg.adapter.model_identity, "torch": torch.__version__,
                   "transformers": transformers_version,
                   "device": "cpu" if args.tiny else torch.cuda.get_device_name(),
                   "elapsed_seconds": time.monotonic() - started})
    if args.tiny:
        from analyze import audit
        from safetensors.numpy import load_file

        with tempfile.TemporaryDirectory(prefix="mdb-observer-cpu-") as directory:
            path = Path(directory) / "observer-operands.safetensors"
            save_operands(arrays, path)
            audit(report, load_file(path))
        print(f"tiny mechanics: {len(report['rows'])} same-parent panels completed", flush=True)
        return
    from mrun import outbox
    from retrieve_weights import manifest

    for index, row in enumerate(report["rows"]):
        outbox.record(str(index), row, kind="visibility-case")
    save_operands(arrays, "observer-operands.safetensors")
    if args.near_reserve and Path("observer-operands.safetensors").stat().st_size > 4_000_000:
        raise RuntimeError("evidence exceeded the compact operand budget")
    outbox.put_file("observer-operands.safetensors")
    outbox.report(report)
    parameter_path = Path("parameter-artifacts.json")
    parameter_path.write_text(json.dumps(manifest(CHECKPOINT), sort_keys=True) + "\n")
    outbox.put_file(parameter_path)


if __name__ == "__main__":
    main()
