"""Install the sealed public wheels into lease-local storage and run the assay."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "sources.json").read_text())
    for filename, expected in manifest.items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source drift: {filename}")
    with tempfile.TemporaryDirectory(prefix="mdb-late-bound-") as target:
        wheels = [str(root / name) for name in manifest if name.endswith(".whl")]
        subprocess.run(["uv", "pip", "install", "--offline", "--no-cache", "--no-deps", "--target", target, *wheels], check=True)
        env = dict(os.environ, PYTHONPATH=target, PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                   TOKENIZERS_PARALLELISM="false")
        subprocess.run([sys.executable, "-u", str(root / "worker.py"), *sys.argv[1:]], env=env, check=True)


if __name__ == "__main__":
    main()
