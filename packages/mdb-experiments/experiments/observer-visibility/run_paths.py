"""Submit one guarded job for 200 archived rank-three gradient paths."""

import argparse
import gzip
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
    parser.add_argument("source_job", type=Path)
    args = parser.parse_args()
    root = args.source_job
    with gzip.open(root / "raw/strong-report.json.gz", "rt") as source:
        report = json.load(source)
    spec = [{"item": row["item"], "alternate_answer": row["alternate_answer"],
             "full_kernel_delta": row["arms"]["r3.cross"]["delta"],
             "start_derivative": row["arms"]["r3.cross"]["predicted"]}
            for row in report["panel"]]
    with tempfile.TemporaryDirectory(prefix="mdb-path-payload-") as directory:
        stage = Path(directory)
        files = {"worker.py": HERE / "path_integration.py", "strong_worker.py": HERE / "strong_worker.py",
                 "bootstrap.py": HERE.parent / "late-bound-cot/bootstrap.py",
                 "rank3-edit-paths.npz": root / "rank3-edit-paths.npz",
                 "parameter-artifacts.json": root / "raw/parameter-artifacts.json",
                 "retrieve_weights.py": HERE.parents[1] / "tools/retrieve_weights.py"}
        for prefix in ("mdb_runtime-", "saturn_pub-"):
            wheel, = args.wheels.glob(prefix + "*.whl")
            files[wheel.name] = wheel
        for name, path in files.items():
            shutil.copyfile(path, stage / name)
        (stage / "path-spec.json").write_text(json.dumps(spec, separators=(",", ":")) + "\n")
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
                      "logical_branches": len(spec) * 33},
                  "source_job": root.name}
        command = ["uv", "run", "--offline", "--no-sync", "--project", "{env}", "python", "bootstrap.py"]
        job = launch(command, experiment="mdb-country-gradient-path", model="qwen2.5-1.5b",
                     task="decode", payload=stage, prefer_host="gpuhost", needs={"cuda": True},
                     config=config, preflight=True, guarded=True, retry_on_kill=False, detach=True,
                     timeout_s=480, priority=50,
                     note="One FP32 eager CUDA model load; 200 immutable source checkpoints, "
                          "33 points per original rank-three edit path, B16 gradients, "
                          "one-token native endpoints. Stop at compact quadrature report.")
        result = HERE.parents[1] / "results/observer-visibility" / job
        shutil.copytree(stage, result / "payload")
        (result / "submission.json").write_text(json.dumps({"job_id": job, "config": config}, indent=2) + "\n")
        print(job, flush=True)


if __name__ == "__main__":
    main()
