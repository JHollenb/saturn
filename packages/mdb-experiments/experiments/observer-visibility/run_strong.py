"""Stage the sealed country panel and submit one finite CUDA lease."""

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
    parser.add_argument("wheels", type=Path)
    parser.add_argument("pilot_raw", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mdb-strong-visibility-") as temp:
        stage = Path(temp)
        sources = {
            "worker.py": HERE / "strong_worker.py",
            "bootstrap.py": HERE.parent / "late-bound-cot/bootstrap.py",
            "STRONG-PROTOCOL.md": HERE / "STRONG-PROTOCOL.md",
            "country-panel.json": HERE / "country-panel.json",
            "prepare_panel.py": HERE / "prepare_panel.py",
            "pilot-report.json": args.pilot_raw / "report.json",
            "pilot-operands.safetensors": args.pilot_raw / "observer-operands.safetensors",
            "parameter-artifacts.json": args.pilot_raw / "parameter-artifacts.json",
            "retrieve_weights.py": HERE.parents[1] / "tools/retrieve_weights.py",
        }
        for stem in ("mdb_runtime-", "saturn_pub-"):
            wheel, = args.wheels.glob(stem + "*.whl")
            sources[wheel.name] = wheel
        for name, path in sources.items():
            shutil.copyfile(path, stage / name)
        hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in stage.iterdir()}
        (stage / "sources.json").write_text(json.dumps(hashes, sort_keys=True) + "\n")
        config = {"backend": "hf", "dtype": "float32", "device": "cuda", "seq_len": 64,
                  "batch_size": 16, "physical_batch_size": 16, "source_sha256": hashes,
                  "backend_options": {"physical_batch_size": 16, "full_prefill_logits": False},
                  "scheduler": {"strict_preflight": True, "retry_on_kill": False},
                  "scheduling_contract": {"execution_model": "finite_local_program", "model_loads": 1,
                      "max_mrun_submissions": 1, "branch_execution": "in_process",
                      "per_branch_mrun_submissions": 0, "per_transition_mrun_submissions": 0,
                      "mrun_retry_policy": "none_for_finite_lease", "collection_policy": "direct_job_only",
                      "logical_branches": 21000},
                  "compact_disk": {"volume_headroom_bytes": 7_000_000, "result_budget_bytes": 4_000_000},
                  "reservation_basis": "prior FP32 MDB Qwen2.5-1.5B lease job-c629e471ca93; "
                                       "additional GPU headroom for 16-branch decode and one-cell backward"}
        command = ["uv", "run", "--offline", "--no-sync", "--project", "{env}", "python", "bootstrap.py"]
        job = launch(command, experiment="mdb-country-visibility-strong", model="qwen2.5-1.5b",
                     task="decode", payload=stage, prefer_host="gpuhost", needs={"cuda": True},
                     config=config, preflight=True, guarded=True, retry_on_kill=False, detach=True,
                     priority=50, timeout_s=720, ram_mb=11220, vram_mb=7200, disk_gb=0.0,
                     note="One frozen FP32 eager CUDA Qwen load. Eight archived pilot cases and 200 "
                          "fold-held-out GeoNames cases, B1 gradient and B16 one-token native replay. "
                          "Stop after the rank ladder and compact archive or the finite lease deadline.")
        destination = HERE.parents[1] / "results" / "observer-visibility" / job
        shutil.copytree(stage, destination / "payload")
        (destination / "submission.json").write_text(
            json.dumps({"job_id": job, "config": config}, indent=2) + "\n")
        print(job, flush=True)


if __name__ == "__main__":
    main()
