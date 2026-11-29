"""Public walkthrough: computed table and model-free preview survive a fresh project read."""
import argparse
import json
import runpy
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1] / "examples/08-neuronpedia-links/link_features.py"


def test_preview_has_no_fabricated_measurements_and_is_idempotent(tmp_path):
    from mdb.core import index
    from mdb.core.project import Project
    from mdb.core.records import verify_record

    preview = runpy.run_path(str(DEMO))["preview"]
    links, record_id = preview(tmp_path / "project")
    assert preview(tmp_path / "project")[1] == record_id
    reader = Project(tmp_path / "project", read_only=True)
    records = list(index.list_records(reader, "neuronpedia-preview"))
    assert len(records) == 1
    record = records[0]
    verify_record(record)
    assert record["authority"] == "supplied"
    assert record["execution"]["model_executed"] is False
    feature = record["body"]["components"][0]["components"][0]
    assert feature["activation"]["state"] == "unresolved"
    assert feature["neuronpedia"] == links[0]


def test_capture_with_tiny_model_and_local_metadata(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from mdb.engine import models

    model = models.tiny_model("qwen3", "fp32")
    monkeypatch.setattr(models, "load_local", lambda *a, **kw: model)
    width = model.config.hidden_size
    dictionary = tmp_path / "sae"
    dictionary.mkdir()
    torch.save({"W_enc": torch.ones(8, width), "b_enc": torch.ones(8),
                "W_dec": torch.ones(width, 8), "b_dec": torch.zeros(width)},
               dictionary / "layer0.sae.pt")
    (dictionary / "config.json").write_text(json.dumps({"k": 2, "hook_point": "resid_post",
        "neuronpedia_ids": {"layer0": "test-model/test-source"}}))
    args = argparse.Namespace(model="tiny-fixture", sae=str(dictionary), layer=0, row=2,
        project=str(tmp_path / "project"), dtype="fp32", device="cpu", tokens="1 5 9 3 7",
        answer=4, foil=9)
    links, _record = runpy.run_path(str(DEMO))["capture"](args)
    assert links and all(x["origin"]["kind"] == "sae-metadata" for x in links)


def test_preview_endpoint_preserves_feature_id_and_link(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mdb.serve.app import create_app

    _, record_id = runpy.run_path(str(DEMO))["preview"](tmp_path / "project")
    client = TestClient(create_app(tmp_path / "project", port=8766), base_url="http://127.0.0.1:8766")
    response = client.get(f"/api/v1/s/neuronpedia-preview/stored/{record_id}")
    assert response.status_code == 200, response.text
    feature = response.json()["data"]["body"]["components"][0]["components"][0]
    assert feature["feature"] == 0  # structural, never converted to a measurement object
    assert feature["neuronpedia"]["url"] == "https://www.neuronpedia.org/gpt2-small/0-res-jb/0"
