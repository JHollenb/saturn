"""The checkpoint JSON Schemas (``mdb.core.checkpoint_schema``) describe what the engine writes.

Real checkpoints of tiny Qwen3 (fp32, CPU): a file with a committed edit and a re-armed hold, a
file with ``history="root"``, a captured value and a dropped hold, a checkpoint of a run
rehydrated from a checkpoint (lineage ``checkpoints``), and a project checkpoint (document and
parts in the store). Their documents and record bodies validate against the schemas
(``jsonschema``, skipped when it is not installed), the schemas' required keys are exactly the
keys ``build`` and ``_body`` emit (drift fails), and the doc names every top-level field."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from mdb.core import checkpoint_schema as cs  # noqa: E402
from mdb.core.kinds import CHECKPOINT_STATE  # noqa: E402
from mdb.engine import checkpoint as states  # noqa: E402
from mdb.engine.models import tiny_model  # noqa: E402
from mdb.ops.debugger import attach, open_tiny  # noqa: E402

P = [1, 5, 9, 3, 7, 2, 11]
LAST = len(P) - 1
DOC = Path(__file__).resolve().parents[1] / "docs" / "CHECKPOINT-SCHEMA.md"


def _source(dbg, name):
    run = dbg.run(P, name=name, prefill=2)
    run.until("t3.L0.h")
    run.set("t3.L0.m", 0.25, "add")
    run.until("t4.L1.p")
    return run


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """``[(document, record body)]`` of four real checkpoints."""
    tmp = tmp_path_factory.mktemp("ck")
    dbg = open_tiny("qwen3", "fp32")
    base = dbg.run(P, name="base", prefill=2)
    base.until(f"t{LAST}.logits")
    out = []
    held = _source(dbg, "held")
    held.hold("t@last.L>0.p", source=base)
    held.dump(tmp / "held.pt")
    out.append(tmp / "held.pt")
    done = _source(dbg, "done")
    done.hold("t@last.L>0.p", source=base)
    done.until(f"t{LAST}.logits")
    done.dump(tmp / "root.pt", history="root", holds="drop")
    out.append(tmp / "root.pt")
    again = dbg.run_from(tmp / "held.pt", name="again")
    again.dump(tmp / "again.pt")
    out.append(tmp / "again.pt")
    loaded = [states.load(path) for path in out]
    pdbg = attach(tiny_model("qwen3", "fp32"), project=tmp / "proj")
    info = pdbg.checkpoint(_source(pdbg, "proj"), "cut")
    loaded.append(states.load(info["state"], project=pdbg.project))
    return [(c.doc, c.record["body"]) for c in loaded]


def test_documents_and_record_bodies_validate(checkpoints):
    jsonschema = pytest.importorskip("jsonschema")
    validators = {}
    for name in cs.SCHEMAS:
        schema = cs.json_schema(name)
        jsonschema.Draft202012Validator.check_schema(schema)
        validators[name] = jsonschema.Draft202012Validator(schema)
    for doc, body in checkpoints:
        validators[cs.DOCUMENT].validate(doc)
        validators[cs.KIND].validate(body)
    docs = [d for d, _ in checkpoints]
    bodies = [b for _, b in checkpoints]
    # the variants the fixture means to cover are there
    assert {d["history"] for d in docs} == {"row", "root"}
    assert any(d["captured"] for d in docs) and any(d["holds"] for d in docs)
    assert any(h["dropped"] for d in docs for h in d["holds"])
    assert any(d["lineage"].get("checkpoints") for d in docs)
    assert {b["document"]["state"] for b in bodies} == {"file", "stored"}
    assert any("ref" in p for d in docs for p in d["parts"])
    # drift is refused: an extra key, a part that is not content-addressed, an unlabelled number
    part = {**docs[0]["parts"][0], "sha256": "x"}
    for bad in ({**docs[0], "extra": 1}, {**docs[0], "parts": [part]}):
        with pytest.raises(jsonschema.ValidationError):
            validators[cs.DOCUMENT].validate(bad)
    with pytest.raises(jsonschema.ValidationError):
        validators[cs.KIND].validate({**bodies[0], "bytes": 1744})


def test_required_keys_are_the_keys_the_engine_emits(checkpoints):
    doc_schema, body_schema = cs.json_schema(cs.DOCUMENT), cs.json_schema(cs.KIND)
    mark = doc_schema["$defs"]["mark"]
    for doc, body in checkpoints:
        assert set(doc) == set(doc_schema["required"]) == set(doc_schema["properties"])
        assert set(body) - set(body_schema["required"]) <= {"store"}
        assert set(body_schema["required"]) <= set(body)
        for m in [*doc["marks"], *doc["ancestry"]]:
            assert set(m) == set(mark["required"])
            if m["cut"] is not None:
                assert set(m["cut"]) == set(doc_schema["$defs"]["cut"]["required"])
        for t in doc["tensors"]:
            assert set(t) == set(doc_schema["$defs"]["tensor"]["required"])
        for p in doc["parts"]:
            assert set(p) - {"ref"} == set(doc_schema["$defs"]["part"]["required"])
        assert set(doc["cursor"]) == set(doc_schema["properties"]["cursor"]["required"])
    # the record kind's own required fields (what verify_record checks) are all required here
    assert set(CHECKPOINT_STATE.required) <= set(body_schema["required"])
    assert (states.SCHEMA, states.FILE_SCHEMA, states.KIND) == (cs.DOCUMENT, cs.FILE, cs.KIND)


def test_the_doc_names_every_top_level_field():
    text = DOC.read_text()
    for name in cs.SCHEMAS:
        schema = cs.json_schema(name)
        missing = [k for k in schema["properties"] if f"`{k}`" not in text]
        assert not missing, f"{name}: {missing} not described in {DOC.name}"
