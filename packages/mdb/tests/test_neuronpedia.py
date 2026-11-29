"""Offline identity resolution: provenance, exact source identity, and no guessed links."""
import hashlib
import json

import pytest

from mdb.core import neuronpedia
from mdb.core.foreign_names import neuronpedia_url


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / "registry.yaml"
    # JSON is valid YAML; no dependency on SAELens or a model checkpoint.
    path.write_text(json.dumps({"suite": {"saes": [
        {"id": "layer0", "neuronpedia": "model/0-source"}, {"id": "layer1"}]}}))
    monkeypatch.setattr(neuronpedia, "_registry_path", lambda: path)
    return path


def test_registry_exact_match_and_digest(registry):
    link = neuronpedia_url(None, "suite", "layer0", 12)
    assert link["url"] == "https://www.neuronpedia.org/model/0-source/12"
    assert link["verified"] == "supplied"
    assert link["origin"] == {"kind": "saelens-registry", "release": "suite", "sae_id": "layer0",
                              "sha256": hashlib.sha256(registry.read_bytes()).hexdigest()}
    for release, sae_id in [("suite", "layer1"), ("suite", "layer2"), ("other", "layer0")]:
        assert neuronpedia_url(None, release, sae_id, 12)["state"] == "unresolved"


def test_override_metadata_registry_precedence(registry):
    mapping = {"suite/layer0": {"model": "override", "source": "source"}}
    metadata = {"neuronpedia_id": "local/source"}
    assert neuronpedia_url(mapping, "suite", "layer0", 0, metadata=metadata) == {
        "url": "https://www.neuronpedia.org/override/source/0", "verified": "supplied"}
    assert neuronpedia_url({}, "suite", "layer0", 0, metadata=metadata)["origin"] == {
        "kind": "sae-metadata"}
    assert neuronpedia_url(None, "suite", "layer0", 0)["origin"]["kind"] == "saelens-registry"


@pytest.mark.parametrize("identity", ["../source", "model/..", "model/source/extra", "https://evil",
                                      {"model": "model"}, None, "model/source?x"])
def test_invalid_override_does_not_fall_back(registry, identity):
    assert neuronpedia_url({"suite/layer0": identity}, "suite", "layer0", 1)["state"] == "unresolved"


def test_absent_broken_and_ambiguous_registry(registry, monkeypatch):
    registry.write_text("[: invalid yaml")
    assert neuronpedia_url(None, "suite", "layer0", 0)["state"] == "unresolved"
    registry.write_text(json.dumps({"suite": {"saes": [
        {"id": "layer0", "neuronpedia": "a/b"}, {"id": "layer0", "neuronpedia": "c/d"}]}}))
    assert neuronpedia_url(None, "suite", "layer0", 0)["state"] == "unresolved"
    monkeypatch.setattr(neuronpedia, "_registry_path", lambda: None)
    assert neuronpedia_url(None, "suite", "layer0", 0)["state"] == "unresolved"
    # Local metadata needs neither the optional registry nor a SAELens release.
    assert neuronpedia_url(None, None, None, 0, metadata={"neuronpedia_id": "a/b"})["url"].endswith("/a/b/0")


def test_registry_can_resolve_exact_repository_file_without_a_release_alias(registry):
    registry.write_text(json.dumps({"suite": {"repo_id": "owner/dictionary", "saes": [
        {"id": "custom-layer-id", "path": "layer0.sae.pt", "neuronpedia": "model/source"}]}}))
    source = {"repo": "owner/dictionary", "file": "layer0.sae.pt"}
    link = neuronpedia_url(None, None, None, 4, metadata=source)
    assert link["url"].endswith("/model/source/4")
    assert link["origin"]["sae_id"] == "custom-layer-id"
    assert neuronpedia_url(None, None, None, 4, metadata={**source, "repo": "wrong"})["state"] == "unresolved"
    assert neuronpedia_url(None, None, None, 4, metadata={**source, "file": "subdir/layer0.sae.pt"})["state"] == "unresolved"


def test_loaded_basis_metadata_survives_into_sealed_component_table(tmp_path):
    torch = pytest.importorskip("torch")
    from mdb import open_tiny
    from mdb.analysis.features import basis as _basis
    from mdb.analysis.predict.consumers import Margin
    from mdb.analysis.symbols import table as symbols
    from mdb.core.records import verify_record

    dbg = open_tiny("qwen3", "fp32", project=False)
    width = dbg.model.config.hidden_size
    g = torch.Generator().manual_seed(3)
    torch.save({"W_enc": torch.randn(8, width, generator=g), "b_enc": torch.ones(8),
                "W_dec": torch.randn(width, 8, generator=g), "b_dec": torch.zeros(width)},
               tmp_path / "layer0.sae.pt")
    (tmp_path / "config.json").write_text(json.dumps({"k": 2, "hook_point": "resid_post",
        "neuronpedia_ids": {"layer0": "test-model/0-test-source"},
        "saelens_release": "test-suite", "saelens_ids": {"layer0": "exact-id"}}))
    basis = _basis.open_set("test", str(tmp_path)).get(0)
    assert basis.describe()["saelens"]["sae_id"] == "exact-id"
    run = dbg.run([1, 5, 9, 3, 7], prefill=1)
    run.until("t4.logits")
    cb = symbols.Binding.component(run, "carrier", "cache.L1.v[kv0,row=2]", basis)
    tab = symbols.table(run, consumer=Margin(4, 4, 9), components=[cb])
    verify_record(tab.records[0])
    features = [c for c in tab.records[0]["body"]["components"][0]["components"] if "feature" in c]
    assert features
    assert all(c["neuronpedia"]["url"].endswith(f"/0-test-source/{c['feature']}") for c in features)
    assert all(c["neuronpedia"]["origin"]["kind"] == "sae-metadata" for c in features)
    # Layer-scoped metadata must not attach the same source to a different layer.
    assert "neuronpedia_id" not in _basis._link_metadata({"neuronpedia_ids": {"layer0": "a/b"}}, 1)
