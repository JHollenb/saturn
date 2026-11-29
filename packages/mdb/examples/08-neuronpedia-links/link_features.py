"""Feature → carrier → consumer → Neuronpedia, saved for the recorded browser.

--preview needs no model, torch or SAELens. Its graph is explicitly illustrative.
Otherwise supply a local supported model and residual SAE; nothing is downloaded.
"""
from __future__ import annotations

import argparse

from mdb.core import index
from mdb.core.foreign_names import neuronpedia_url
from mdb.core.kinds import SYMBOL_TABLE  # noqa: F401 (registers the record kind)
from mdb.core.project import Project
from mdb.core.records import seal_record


def preview(project_path):
    """A display-only fixture with a real dictionary identity, no computed activations."""
    sid, identity = "neuronpedia-preview", "illustrative-neuronpedia-link"
    execution = {"kind": "display-only", "model_executed": False}
    project = Project(project_path)
    project.open_session(sid, model_identity=identity, execution=execution)
    missing = {"state": "unresolved", "reason": "display-only preview; no model was executed"}
    # Source identity published in SAELens's gpt2-small-res-jb registry entry.
    # This is metadata supplied to the resolver, not a claim that MDB steps GPT-2.
    link = neuronpedia_url(None, "gpt2-small-res-jb", "blocks.0.hook_resid_pre", 0,
                          metadata={"neuronpedia_id": "gpt2-small/0-res-jb"})
    body = {"schema": "mdb-symbol-table-v1", "where": "display-only", "consumer": "illustrative",
            "bindings": [], "min_mass": missing,
            "unbound": {"mass": missing, "readout": missing,
                        "meaning": "Display-only preview; no bindings or model measurements."},
            "page": {"offset": 0, "limit": 1, "total": 0},
            "components": [{"binding": "Illustrative carrier (no model executed)",
                "cell": "illustrative carrier", "consumer": "illustrative consumer",
                "rounding_to_consumer": missing, "cell_to_consumer": missing,
                "components": [{"component": "feature[0] (display only)", "feature": 0,
                    "activation": missing, "to_consumer": missing, "neuronpedia": link,
                    "saelens": {"release": "gpt2-small-res-jb", "sae_id": "blocks.0.hook_resid_pre"}},
                    {"component": "error (not measured)", "to_consumer": missing}]}]}
    record = seal_record(session_id=sid, kind="symbol-table", model_identity=identity,
                         execution=execution, authority="supplied", body=body)
    index.put_record(project, record)
    return [link], record["id"]


def capture(args):
    import mdb
    from mdb.analysis import Margin
    from mdb.analysis.features import basis as sae
    from mdb.analysis.symbols import table as symbols
    from mdb.engine.models import load_local

    model = load_local(args.model, dtype=args.dtype, device=args.device)
    dbg = mdb.attach(model, project=args.project)
    basis = sae.open_set("dictionary", args.sae, layers=[args.layer]).get(args.layer)
    # A post-residual dictionary at L holds the input of L+1.
    layer = basis.layer + (1 if basis.port == "h_out" else 0)
    tokens = [int(t) for t in args.tokens.split()]
    if not 1 <= args.row < len(tokens) - 1:
        raise ValueError("--row must be >= 1 and earlier than the final token")
    if layer >= dbg.adapter.layers:
        raise ValueError("this SAE has no following value-cell layer in the model")
    run = dbg.run(tokens, prefill=args.row)
    run.until(f"t{len(tokens) - 1}.logits")
    binding = symbols.Binding.component(run, "carrier", f"cache.L{layer}.v[kv0,row={args.row}]", basis)
    # Automatic resolution uses basis metadata, then installed SAELens registry metadata.
    table = symbols.table(run, consumer=Margin(len(tokens) - 1, args.answer, args.foil),
                          components=[binding], session_id=dbg.session_id)
    for record in table.records:
        index.put_record(dbg.project, record)
    links = [c["neuronpedia"] for c in table.report["components"][0]["components"] if "feature" in c]
    return links, table.records[0]["id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--model", help="local supported Hugging Face checkpoint")
    parser.add_argument("--sae", help="local residual SAE directory")
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--row", type=int, default=2)
    parser.add_argument("--tokens", default="1 5 9 3 7", help="token ids for YOUR model")
    parser.add_argument("--answer", type=int, default=4)
    parser.add_argument("--foil", type=int, default=9)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="fp32")
    args = parser.parse_args()
    if not args.preview and not (args.model and args.sae):
        parser.error("give --preview, or both --model and --sae")
    links, record_id = preview(args.project) if args.preview else capture(args)
    print(f"Saved symbol-table record {record_id}")
    for link in links:
        print(link.get("url") or link["reason"])
    print(f"mdb serve --project {args.project}")
    print("Open Symbols, select the recorded table, then follow a feature's Neuronpedia link.")


if __name__ == "__main__":
    main()
