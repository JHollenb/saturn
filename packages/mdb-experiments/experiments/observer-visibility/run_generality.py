"""Run one guarded phase of the observer generality panel."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from mrun.client.submit import launch


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("small", "7b", "7b-address"))
    parser.add_argument("wheels", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    address = args.mode == "7b-address"
    big = args.mode != "small"
    batch = 12 if address else 8 if big else 16
    dtype = "bfloat16" if big else "float32"
    with tempfile.TemporaryDirectory(prefix="mdb-generality-payload-") as directory:
        stage = Path(directory)
        files = {"worker.py": HERE / "generality.py", "strong_worker.py": HERE / "strong_worker.py",
                 "bootstrap.py": HERE.parent / "late-bound-cot/bootstrap.py",
                 "generality-panel.json": HERE / "generality-panel.json",
                 "prepare_generality.py": HERE / "prepare_generality.py",
                 "retrieve_weights.py": HERE.parents[1] / "tools/retrieve_weights.py"}
        if address:
            files["worker.py"] = HERE / "seven_b_address.py"
            files["generality.py"] = HERE / "generality.py"
        if not big or address:
            files["parameter-artifacts.json"] = args.archive
        for prefix in ("mdb_runtime-", "saturn_pub-"):
            wheel, = args.wheels.glob(prefix + "*.whl")
            files[wheel.name] = wheel
        for name, path in files.items():
            shutil.copyfile(path, stage / name)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()}
        (stage / "sources.json").write_text(json.dumps(hashes, sort_keys=True) + "\n")
        config = {"backend": "hf", "dtype": dtype, "device": "cuda",
                  "seq_len": 64, "batch_size": batch, "physical_batch_size": batch, "source_sha256": hashes,
                  "backend_options": {"physical_batch_size": batch, "full_prefill_logits": False},
                  "scheduler": {"strict_preflight": True, "retry_on_kill": False},
                  "scheduling_contract": {"execution_model": "finite_local_program", "model_loads": 1,
                      "max_mrun_submissions": 1, "branch_execution": "in_process",
                      "per_branch_mrun_submissions": 0, "per_transition_mrun_submissions": 0,
                      "mrun_retry_policy": "none_for_finite_lease", "collection_policy": "direct_job_only",
                      "logical_branches": 24000 if not big else 6500}}
        reservation = {}
        if big:
            # Resident GPU weight size is governed by the explicit host
            # tier in generality.py rather than all-FP/BF16 residency.
            config["weight_placement"] = "BF16, host-offloaded embeddings and first five blocks"
            reservation = {"ram_mb": 22000, "vram_mb": 12900, "pin_reservation": True}
        command = ["uv", "run", "--offline", "--no-sync", "--project", "{env}", "python",
                   "bootstrap.py"]
        if not address:
            command.append(args.mode)
        note = ("Screen 64 7B layer/group addresses on 20 discovery prefixes, seal the selected "
                "address, then test its rank ladder on 40 reserved prefixes with matched controls."
                if address else
                "One resident model; native one-token cache edits, held-out capital ladder "
                "and 400 city identity views. B8 and BF16 host weight offload on 7B."
                if big else "One resident FP32 Qwen 1.5B load; B16 edits on capital L16/L25, "
                "currency and language L22, then cross-view city identity.")
        job = launch(command, experiment=f"mdb-country-generality-{args.mode}",
                     model="qwen2.5-7b" if big else "qwen2.5-1.5b", task="decode",
                     payload=stage, prefer_host="gpuhost", needs={"cuda": True},
                     config=config, preflight=True, guarded=True, retry_on_kill=False, detach=True,
                     timeout_s=810 if big else 600, priority=50,
                     note=note,
                     **reservation)
        result = HERE.parents[1] / "results/observer-visibility" / job
        shutil.copytree(stage, result / "payload")
        (result / "submission.json").write_text(json.dumps({"job_id": job, "config": config}, indent=2) + "\n")
        print(job, flush=True)


if __name__ == "__main__":
    main()
