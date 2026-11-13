"""Stage one own-state fifty-six-transition forecast and four native decodes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import runpy
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def execution_intent():
    from mdb_lanes.execution_environment import intent

    result = intent()
    for key, variable, fallback in (
        ("uv_cache_dir", "MDB_WORKER_UV_CACHE_DIR", "/data/b/mdb/uv-cache"),
        ("torch_home", "MDB_WORKER_TORCH_HOME", "/data/b/mdb/torch"),
        ("extra_model_roots", "MDB_WORKER_MODEL_ROOTS", "/data/a/llm-models"),
    ):
        result[key] = os.environ.get(variable, fallback)
    if any(not result[k].startswith("/") or result[k].startswith("/Users/")
           for k in ("uv_cache_dir", "torch_home")):
        raise ValueError("Linux CUDA cache paths must be worker-native and absolute")
    return result


def sealed_worker_command(request):
    """Bind actual launch arguments to staged intent despite ambient defaults."""
    from mdb_lanes.payload import worker_command

    environment = request["execution_environment"]
    if any(not environment[k].startswith("/") or environment[k].startswith("/Users/")
           for k in ("uv_cache_dir", "torch_home")):
        raise ValueError("Linux CUDA cache paths must be worker-native and absolute")
    command = worker_command("flux_two_pass_campaign.py")
    for variable, key in (("UV_LINK_MODE", "uv_link_mode"), ("UV_CACHE_DIR", "uv_cache_dir"),
                          ("TORCH_HOME", "torch_home"), ("LLM_MODELS_EXTRA_ROOT", "extra_model_roots")):
        positions = [i for i, value in enumerate(command) if value.startswith(variable + "=")]
        if len(positions) != 1:
            raise ValueError("public worker environment ABI differs: " + variable)
        command[positions[0]] = variable + "=" + environment[key]
    command[command.index("--python") + 1] = environment["python"]
    requirements = [command[i + 1] for i, value in enumerate(command) if value == "--with"]
    if [value for value in requirements if not value.startswith("./")] != environment["requirements"]:
        raise ValueError("worker dependency requirements differ from staged intent")
    return command



PRIOR_WORKER_SHA256 = "7f1a6370c993af0808857ace14ab17aaf3b802ea65db47eb2adb2f5cbc891d4d"
TRACKED_ANALYSIS_REF = "44a5215"
PRIOR_HELPERS = ("flux_final_latent_campaign.py", "flux_joint_tail_campaign.py", "flux_joint_chain_campaign.py", "flux_reentry_campaign.py", "flux_reentry_reference.py",
    "flux_step_boundary_campaign.py", "flux_step_boundary_reference.py",
    "flux_transition_reference.py", "flux_mlp_replacement.py", "flux_attention_replacement_campaign.py",
    "flux_single_contexts.py")
CORRECTED_ANALYZERS = ("analyze_flux_reentry.py",)
NEW_ANALYZERS = ("analyze_flux_two_pass.py", "collect_flux_two_pass.py")


def scheduler_endpoint(request=None):
    expected = "http://192.0.2.10:9025" if request is None else request["scheduler_url"]
    endpoint = os.environ.setdefault("MRUN_URL", expected)
    if not endpoint.startswith(("http://", "https://")) or (request is not None and endpoint != expected):
        raise ValueError("scheduler endpoint differs from sealed request")
    return endpoint


def closure_module_sha256():
    import inspect

    import mdb_lanes.flux_forecast_closure as closure

    return sha(Path(inspect.getfile(closure)))


def joint_closure_module_sha256():
    import inspect

    import mdb_lanes.flux_joint_forecast_closure as closure

    return sha(Path(inspect.getfile(closure)))


def tail_closure_module_sha256():
    import inspect

    import mdb_lanes.flux_joint_tail_closure as closure

    return sha(Path(inspect.getfile(closure)))


def final_closure_module_sha256():
    import inspect

    import mdb_lanes.flux_final_latent_closure as closure

    return sha(Path(inspect.getfile(closure)))


def derived_terminal_module_sha256():
    import inspect

    import mdb_lanes.flux_derived_terminal as derivation

    return sha(Path(inspect.getfile(derivation)))


def prior_sources(prior_run):
    """Read immutable qualified payload, never live legacy scientific helpers."""
    request = read(prior_run / "request.json")
    unsigned = {key: value for key, value in request.items() if key != "request_sha256"}
    if hashlib.sha256(json.dumps(unsigned, sort_keys=True, allow_nan=False).encode()).hexdigest() != request.get("request_sha256"):
        raise ValueError("qualified prior request seal differs")
    expected = request["source_hashes"]
    result = {}
    for name in PRIOR_HELPERS:
        path = prior_run / "payload" / name
        if name not in expected or sha(path) != expected[name]:
            raise ValueError("qualified prior scientific helper differs: " + name)
        result[name] = path
    if expected["flux_final_latent_campaign.py"] != PRIOR_WORKER_SHA256:
        raise ValueError("prior native project/readout profile differs")
    return result, request


def independent_sources(here, prior_run):
    """Preserve qualified old math; explicitly override the corrected old reader."""
    import subprocess

    request = read(prior_run / "request.json")
    result, authorities = {}, {}
    for name, expected in request["independent_math_sources"].items():
        path = prior_run / "independent-math-freeze" / name
        if sha(path) != expected:
            raise ValueError("prior independent mathematical source differs: " + name)
        result[name] = path.read_bytes()
        authorities[name] = {"authority": "prior request-pinned independent-math-freeze", "sha256": expected}
    for name in CORRECTED_ANALYZERS:
        raw = subprocess.run(["git", "show", TRACKED_ANALYSIS_REF + ":packages/mdb/qualification/" + name],
            cwd=here.parents[2], check=True, capture_output=True).stdout
        result[name] = raw
        authorities[name] = {"authority": "corrected reader, tracked Git " + TRACKED_ANALYSIS_REF,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "original_preoutcome_sha256": request["independent_math_sources"][name]}
    for name in NEW_ANALYZERS:
        result[name] = (here / name).read_bytes()
        authorities[name] = {"authority": "new pre-outcome saved-only analysis/custody source",
            "sha256": hashlib.sha256(result[name]).hexdigest()}
    return result, authorities


def storage_plan(config):
    """Major native parameter/complete prediction framing; all-file bound is separate."""
    import numpy as np

    shapes = {"fused_weight": ((27648, 3072), "<u2"), "output_weight": ((3072, 12288), "<u2"),
        "native_register": ((1, 1536, 3072), "<u2"), "predicted_register": ((1, 1536, 3072), "<f4"),
        "image_embed_weight": ((3072, 128), "<u2"), "text_embed_weight": ((3072, 7680), "<u2"),
        "time1_weight": ((3072, 256), "<u2"), "time2_weight": ((3072, 3072), "<u2"),
        "joint_mod_weight": ((18432, 3072), "<u2"), "single_mod_weight": ((9216, 3072), "<u2"),
        "joint_square_weight": ((3072, 3072), "<u2"), "joint_ff_in_weight": ((18432, 3072), "<u2"),
        "joint_ff_out_weight": ((3072, 9216), "<u2")}
    members = {}
    for name, (shape, dtype) in shapes.items():
        header = io.BytesIO()
        value_type = np.dtype(dtype)
        np.lib.format.write_array_header_1_0(header, {"descr": np.lib.format.dtype_to_descr(value_type),
            "fortran_order": False, "shape": shape})
        members[name] = {"shape": list(shape), "dtype": str(value_type),
            "bytes": header.tell() + math.prod(shape) * value_type.itemsize, "header_bytes": header.tell()}
    old = 20 * (members["fused_weight"]["bytes"] + members["output_weight"]["bytes"])
    project = sum(members[name]["bytes"] for name in ("image_embed_weight", "text_embed_weight", "time1_weight",
        "time2_weight", "single_mod_weight")) + 2 * members["joint_mod_weight"]["bytes"]
    joint_bank = 8 * members["joint_square_weight"]["bytes"] + 2 * (
        members["joint_ff_in_weight"]["bytes"] + members["joint_ff_out_weight"]["bytes"])
    joint = 5 * joint_bank
    outputs = 52 * members["predicted_register"]["bytes"]
    limits = config["transport_limits"]
    if (any(value["bytes"] > limits["max_member_bytes"] for value in members.values())
            or old + project + joint + outputs > limits["max_expanded_bytes"]
            or outputs + (128 << 20) > config["transaction_max_bytes"]
            or config["transaction_max_bytes"] > limits["max_member_bytes"]):
        raise ValueError("complete two-pass forecast/parameter geometry exceeds declared custody bounds")
    return {"schema": "mdb-flux-two-pass-storage-plan-v1", "members": members,
        "single_parameter_bytes_lower_bound": old, "distinct_single_parameter_banks": 20,
        "complete_passes": 2, "single_banks_reused_across_passes": 20,
        "new_unique_single_banks_over_prior": 0, "complete_output_registers": 52, "project_parameter_bytes_lower_bound": project,
        "joint_parameter_bytes_lower_bound": joint, "joint_parameter_banks": 5,
        "one_joint_parameter_bank_bytes_lower_bound": joint_bank, "parameter_bytes_lower_bound": old + project + joint,
        "complete_output_bytes_lower_bound": outputs,
        "framing_and_small_fields_allowance_bytes": 128 << 20,
        "estimated_prediction_bytes_with_allowance": outputs + (128 << 20), "transaction_max_bytes": config["transaction_max_bytes"],
        **limits, "scope": "Major NPY framing/lower bounds, excluding small norm weights/context and witnesses. One parameter bank widened at a time; actual all-file/member inventory remains authoritative. No stdout tensor/archive transport."}


def stage(run_dir, *, prior_run=None):
    from mdb_lanes.job_support import one_lease_scheduling_contract
    from mdb_lanes.payload import stage_worker

    here = Path(__file__).resolve().parent
    prior_run = Path(prior_run) if prior_run is not None else here.parents[3] / "artifacts/mdb-flux-final-latent-20261105/run-01"
    old, prior_request = prior_sources(prior_run)
    independent, authorities = independent_sources(here, prior_run)
    worker = here / "flux_two_pass_campaign.py"
    engine = runpy.run_path(str(worker))
    c = engine["contract"]({})
    config = {"schema": "mdb-flux-two-pass-plan-v1", "model": "flux2-klein-4b-distilled",
        "model_path": "/data/a/llm-models/FLUX.2-klein-4B",
        "expected_checkpoint_sha256": "dd976d67036c4a0a55642f702dcb3740ba7a4f367557596572baac168330904f",
        "expected_closure_module_sha256": closure_module_sha256(),
        "expected_joint_closure_module_sha256": joint_closure_module_sha256(),
        "expected_tail_closure_module_sha256": tail_closure_module_sha256(),
        "expected_final_closure_module_sha256": final_closure_module_sha256(),
        "expected_derived_terminal_module_sha256": derived_terminal_module_sha256(),
        "context": c["context"], "height": 512, "width": 512, "steps": 4, "block_indices": c["block_indices"],
        "logical_steps": c["logical_steps"],
        "selector": {"logical_step": 2, "phase": "project", "index": None},
        "cpu_threads": 4, "query_chunk": 64, "projection_chunk": 256, "neuron_chunk": 256, "retain_fields": False,
        "sample_indices": engine["SAMPLE_INDICES"], "image_sample_indices": engine["IMAGE_SAMPLE_INDICES"],
        "branches": c["branches"], "branch_execution_order": c["execution_order"], "observation_plan": c["observation_plan"],
        "array_storage": "bf16-bits", "archive_integer_ids": "native-int64",
        **{"max_" + key: c["counts"][key] for key in ("adapter_steps", "acts", "candidate_calls", "images", "vae_calls")},
        "max_wall_seconds": 1200, "transaction_max_bytes": 1536 << 20,
        "transport_method": "planned-authenticated-ssh-manifest",
        "transport_limits": {"max_expanded_bytes": 14 << 30, "max_member_bytes": 1536 << 20},
        "hypotheses": {
            "H-chain": "Observed step2/project supplies Z2, source conditioning, IDs and schedule. Two complete own-state project/joint0..4/single0..19/readout/Euler passes predict Z4 before selected native entries. No native intermediate refresh.",
            "H-derived-terminal": "A source-bound terminal clock/reset scaffold derives from the observed project prefix, retaining its latent only as explicit placeholder. One public four-port Act installs sealedPZ4; actual nativeVAE renders fullP before the56-transition native reference. Derivation is separate metadata, never a native continuation receipt.",
            "H-consumer": "Execution order fullP,native,sham,bridge. Source/clock contracts match at final terminal project0. Native56 reference and22 native bridge consume no oracle inputs in the forecast; threeActs and fourVAE calls, with selected transformer entry counts zero at seal and first predicted image.",
            "H-error": "Preserve complete56stage discrepancies, whole-final-step carried/local finite differences, all signed field/endpoint observations and four actual nativeVAE images. No numerical accuracy or semantic gates."},
        "terminal_status": "unassessed",
        "scope": "One fresh seed109 prompt/history;134native/3Acts/137executionreceipts/4VAE plus one separately self-sealed nonnative derivation record,1load/encode/noise. Observed step2/project,56ownstate math stages. NativeVAE render of complete predictedZ4 precedes selected native56reference. No raw-prompt or independent RGB forecast, retries, family induction or speedup claim."}
    engine["validate_config"](config)
    config["storage_plan"] = storage_plan(config)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    save(run_dir / "plan.json", config)
    extras = [(path, name) for name, path in old.items()]
    extras.append((run_dir / "plan.json", "plan.json"))
    preflight = run_dir / "preflight.v1.json"
    save(preflight, {"schema_version": "mrun-preflight-config-v1",
        "hashed_roots": [worker.name, *old, "plan.json", preflight.name],
        "path_token_allowlist": ["flux-two-pass-result", config["model_path"]]})
    extras.append((preflight, preflight.name))
    raw = (json.dumps(config, sort_keys=True) + "\n").encode()
    request = {"schema": "mdb-flux-two-pass-request-v1", "config": config, "scheduler_url": scheduler_endpoint(),
        "launcher_source_sha256": sha(Path(__file__)), "task_family": "forward", "model": config["model"],
        "backend": "diffusers", "device": "cuda", "dtype": "bfloat16", "batch_size": 1, "height": 512,
        "width": 512, "needs": {"cuda": True}, "execution_environment": execution_intent(),
        "config_bytes_sha256": hashlib.sha256(raw).hexdigest(),
        "source_hashes": {name: sha(path) for path, name in [(worker, worker.name), *extras]},
        "source_authorities": {"prior_request_sha256": prior_request["request_sha256"],
            "prior_worker_sha256": PRIOR_WORKER_SHA256, "legacy_sources": {name: sha(path) for name, path in old.items()}},
        "independent_math_sources": {name: hashlib.sha256(value).hexdigest() for name, value in independent.items()},
        "independent_source_authorities": authorities,
        "scheduling_contract": one_lease_scheduling_contract(model_loads=1, logical_operations=4, logical_branches=4,
            logical_checkpoint_replays=4, max_local_work_items=64,
            checkpoint_policy="Clean prefix56 tostep2/project. Seal56 mathstages. Derive terminal clock/reset andapply1fullPAct/render before reference56; then native/sham/bridge22,3Acts total. Separate derivationmetadata; no per-rowjobs/retries."),
        "resource_exception": {"ram_mb": 12288, "vram_mb": 13000, "disk_gb": 16,
            "calibration_job": "job-3a8a9795960a", "measured_peak_rss_mb": 8762.2,
            "measured_peak_vram_mb": 9772.0,
            "reason": "Prior final-latent measured8762.2MB RSS/9772MB VRAM,740.32s,9.77GB retained. Two fullpasses add12math register stages; existing20single and5joint weight banks reused without duplication, matrices streamed. Retain12288MB RAM/13000MB VRAM measured exception with forecast delta, CPU4,disk16GB,14GiB actual output bound. Expected900s (850-900estimate),worker1200/outer1350s,no retries; independent source/admission review before execution."}}
    request["request_sha256"] = hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()
    save(run_dir / "request.json", request)
    stage_worker(run_dir / "payload", worker=worker, config=config, request=request, config_bytes=raw, additional_files=extras)
    freeze = run_dir / "independent-math-freeze"
    freeze.mkdir()
    for name, content in independent.items():
        with (freeze / name).open("xb") as stream:
            stream.write(content)
    return {"submitted": False, "run_dir": str(run_dir), "request_sha256": request["request_sha256"]}


def submit_staged(run_dir):
    from mdb_lanes.job_support import guarded_mrun_launch

    if (run_dir / "submission.json").exists():
        raise ValueError("finite assay has already been admitted")
    request = read(run_dir / "request.json")
    unsigned = {k: v for k, v in request.items() if k != "request_sha256"}
    if (hashlib.sha256(json.dumps(unsigned, sort_keys=True, allow_nan=False).encode()).hexdigest() != request["request_sha256"]
            or sha(Path(__file__)) != request["launcher_source_sha256"]
            or any(sha(run_dir / "payload" / name) != digest for name, digest in request["source_hashes"].items())
            or any(sha(run_dir / "independent-math-freeze" / name) != digest for name, digest in request["independent_math_sources"].items())
            or read(run_dir / "plan.json") != request["config"]):
        raise ValueError("staged source/plan/independent math/launcher changed")
    scheduler_endpoint(request)
    config, resources = request["config"], request["resource_exception"]
    note = ("Klein4B CUDA BF16 B1 512 seed109:observedZ2/project; seal56ownstate mathstages. "
        "Derivedterminal+fullPAct/VAE BEFORE56native reference; bridge22.134native/3Acts/137receipts/4VAE. "
        "4CPU12288RAM13000VRAM16GBdisk; expected900/worker1200/outer1350s,no retries. "
        "Oneextra derivationmetadata; SSH14GiB/1.5GiBmember. Preserve allnumeric misses; stop mechanics/census breach.")
    if len(note) > 500:
        raise ValueError("queue note too long")
    command = sealed_worker_command(request)
    save(run_dir / "admission-command.json", {"command": command, "request_sha256": request["request_sha256"],
        "launcher_source_sha256": sha(Path(__file__))})
    job = guarded_mrun_launch(command, request=request, model=config["model"], task="forward",
        experiment="mdb-flux-two-pass", payload=run_dir / "payload", prefer_host="gpuhost", gpu=True, needs=request["needs"],
        ram_mb=resources["ram_mb"], vram_mb=resources["vram_mb"], disk_gb=resources["disk_gb"], cpu_threads=4,
        est_wall_s=900, timeout_s=1350, retry_on_kill=False, preflight=True, note=note)
    save(run_dir / "submission.json", {"job_id": str(job)})
    return {"job_id": str(job), "run_dir": str(run_dir)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--prior-run", type=Path)
    parser.add_argument("--submit-staged", action="store_true")
    args = parser.parse_args()
    print(json.dumps(submit_staged(args.run_dir.resolve()) if args.submit_staged
        else stage(args.run_dir.resolve(), prior_run=args.prior_run)))
