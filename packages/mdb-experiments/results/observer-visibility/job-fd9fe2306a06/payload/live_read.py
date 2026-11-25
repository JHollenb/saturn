"""Read the fitted country projection at an already reached MDB attention stop."""

import json
from pathlib import Path

import torch
from mdb.analysis.reads import head_mix
from safetensors.torch import load_file


class CountryReadout:
    def __init__(self, report, readout, center, centroids):
        self.model_identity = report["model_identity"]
        self.layer = report["layer"]
        self.group = report["kv_group"]
        self.classes = report["classes"]
        self.readout = readout
        self.offset = readout @ center
        self.centroids = centroids

    @classmethod
    def open(cls, directory):
        """Load the fitted readout and specimen identity from a collected raw bundle."""
        root = Path(directory)
        report = json.loads((root / "report.json").read_text())
        tensors = load_file(root / "observer-operands.safetensors")
        return cls(report, tensors["fit.readout"], tensors["fit.center"], tensors["fit.centroids"])

    def read(self, run, reader_row, source_row):
        """Report the supplied source row's direct write, using the native route at the reader."""
        if run.adapter.model_identity != self.model_identity:
            raise ValueError("the country readout is bound to another model")
        if not 0 <= source_row < reader_row:
            raise ValueError("the source must be an already written row")
        mix = head_mix(run, reader_row, self.layer, lazy=True)
        heads = [head for head, kv_group in enumerate(mix.kappa) if kv_group == self.group]
        coordinates = torch.stack([
            mix.scalar_parts(axis)[heads, source_row].sum().cpu() for axis in self.readout
        ]) - self.offset
        distances = torch.linalg.vector_norm(self.centroids - coordinates, dim=1)
        return {
            "country": self.classes[int(distances.argmin())],
            "coordinates": coordinates.tolist(),
            "distances": dict(zip(self.classes, distances.tolist())),
            "source": f"cache.L{self.layer}.v[kv{self.group},row={source_row}]",
            "reader": f"t{reader_row}.L{self.layer}.p",
        }
