"""Submit one CUDA lease and retain its sealed MDB wheels and experiment sources."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from mrun.client.submit import launch


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
RESULTS = EXPERIMENTS / "results" / HERE.name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", type=Path)
    parser.add_argument("--near-reserve", action="store_true",
                        help="use the measured compact-disk admission on Gpuhost")
    parser.add_argument("--verify-live", type=Path, metavar="RAW",
                        help="verify the frozen readout from an archived raw bundle at its live stop")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="mdb-observer-payload-") as temp:
        stage = Path(temp)
        late_bound = HERE.parent / "late-bound-cot"
        sources = [HERE / "worker.py", HERE / "PROTOCOL.md", late_bound / "bootstrap.py",
                   EXPERIMENTS / "tools" / "retrieve_weights.py"]
        for stem in ("mdb_runtime-", "saturn_pub-"):
            wheels = list(args.wheels.glob(stem + "*.whl"))
            if len(wheels) != 1:
                parser.error(f"expected exactly one {stem} wheel")
            sources.extend(wheels)
        for source in sources:
            shutil.copyfile(source, stage / source.name)
        if args.verify_live:
            shutil.copyfile(HERE / "live_read.py", stage / "live_read.py")
            for filename in ("report.json", "observer-operands.safetensors", "parameter-artifacts.json"):
                target = filename if filename == "parameter-artifacts.json" else f"reference-{filename}"
                shutil.copyfile(args.verify_live / filename, stage / target)
        hashes = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in stage.iterdir()}
        (stage / "sources.json").write_text(json.dumps(hashes, sort_keys=True) + "\n")
        config = {
            "backend": "hf", "dtype": "float32", "device": "cuda",
            "seq_len": 128, "batch_size": 1, "physical_batch_size": 1,
            "backend_options": {"physical_batch_size": 1, "full_prefill_logits": False},
            "source_sha256": hashes,
            "scheduler": {"strict_preflight": True, "retry_on_kill": False},
            "scheduling_contract": {"execution_model": "finite_local_program", "model_loads": 1,
                "max_mrun_submissions": 1, "branch_execution": "in_process", "per_branch_mrun_submissions": 0,
                "per_transition_mrun_submissions": 0, "mrun_retry_policy": "none_for_finite_lease",
                "collection_policy": "direct_job_only", "logical_branches": 8 if args.verify_live else 96},
        }
        command = ["uv", "run", "--offline", "--no-sync", "--project", "{env}", "python",
                   "bootstrap.py"]
        reservation = {}
        if args.near_reserve:
            command.append("--near-reserve")
            # Gpuhost's dashboard rounds available disk to tenths of a GB. The
            # worker checks the hard 5 GB reserve using actual free bytes.
            # RAM/VRAM use the existing measured FP32 Qwen 1.5B MDB lane.
            reservation = {"ram_mb": 11220, "vram_mb": 6245, "disk_gb": 0.0}
            config["compact_disk"] = {"byte_headroom_required": 4_000_000 if args.verify_live else 16_000_000,
                                      "prior_mdb_lane": "job-cab0f410fa80",
                                      "reservation": reservation}
        if args.verify_live:
            command.append("--verify-live")
        note = ("Verify the archived country projection at L22.p on eight native B1 reader rows "
                "before advancing each row to logits. One Qwen2.5-1.5B FP32 eager CUDA load."
                if args.verify_live else
                "Country-bridge visibility ladder on frozen Qwen2.5-1.5B FP32 eager CUDA. "
                "One resident load, batch 1, 16 passive captures, eight same-parent panels "
                "of ten branches with at most two own tokens, then archive custody. "
                "Stop after the eight panels or at the finite lease deadline.")
        job = launch(command, experiment="mdb-observer-visibility", model="qwen2.5-1.5b",
                     task="decode", payload=stage, prefer_host="gpuhost", needs={"cuda": True},
                     config=config, preflight=True, guarded=True, retry_on_kill=False, detach=True,
                     note=note,
                     priority=50, timeout_s=600, **reservation)
        destination = RESULTS / job
        shutil.copytree(stage, destination / "payload")
        (destination / "submission.json").write_text(
            json.dumps({"job_id": job, "config": config}, indent=2) + "\n")
        print(job, flush=True)


if __name__ == "__main__":
    main()
