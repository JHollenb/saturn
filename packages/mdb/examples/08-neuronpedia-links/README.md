# From a component graph to Neuronpedia

This walkthrough saves a symbol table, opens its component graph in the browser, and follows
a feature to its Neuronpedia page. The saved URL works without loading a model or SAELens in
the viewer.

## Try the browser with no model

Install MDB and Saturn-pub together as described in the package README, adding MDB's `serve`
extra. From this directory:

```sh
python link_features.py --preview --project ./preview
mdb serve --project ./preview
```

Open the printed loopback URL (the browser app must be built first: a pip install from Git
has none; see [docs/INSTALL.md](../../docs/INSTALL.md#the-web-viewer)). Select the `neuronpedia-preview` session, then **Symbols**.
Under **Feature components**, follow **Neuronpedia ↗** on feature 0. The graph connects that
feature to an illustrative carrier and consumer. The link opens in a separate tab.

The preview uses the published dictionary identity `gpt2-small/0-res-jb`. Its identity is
supplied metadata from SAELens's `gpt2-small-res-jb` entry, not a measurement. No model is run,
all numeric quantities are explicitly unavailable, and the graph is labelled illustrative.
This does not add GPT-2 support to the debugger.

## Capture a computed component table

Use a supported local model (Qwen2, Qwen3, Llama or Mistral) and a matching residual SAE in
MDB's local `config.json` + `layerN.sae.pt` layout. Install the `autoregressive` extra.
The model, dictionary, hook, layer and feature numbering must match; a URL does not verify
that correspondence. The following is a template: use token IDs and answer/foil IDs from
your model's tokenizer.

```sh
python link_features.py \
  --model /path/to/checkpoint --sae /path/to/residual-saes \
  --layer 0 --row 2 --tokens '1 5 9 3 7' --answer 4 --foil 9 \
  --device cpu --dtype fp32 --project ./captured
mdb serve --project ./captured
```

The script steps the source row, decomposes a KV value cell into feature, bias and error
components, seals the table, and indexes it in the project. In **Symbols**, select the saved
table. Each feature node shows its activation, direct consumer share and available
Neuronpedia link. The graph retains error/other-feature components and the carrier's rounding
term. The shares use fixed attention and readout; they are not finite intervention effects.

## Automatic resolution

Resolution is offline, in this order:

1. An explicit `symbols.table(..., neuronpedia={...})` override for `release/sae_id`.
2. The basis's `source["neuronpedia_id"]`, a `model/source` string.
3. The installed SAELens registry's exact release and SAE entry, using its `neuronpedia` field.
   Without a release alias, a unique exact repository-id/file-path match also resolves.
   Ambiguous entries and basename-only matches do not resolve.

To enable registry lookup, add the `saelens` extra to your MDB installation. No SAELens
Python code is imported for lookup, and no network request runs. The registry file's sha256
is saved with automatic registry links. Local metadata links carry `origin.kind=sae-metadata`.
Both remain labelled `supplied`; MDB does not verify that a remote page exists.

For local multi-layer sets, add identities to their existing `config.json`:

```json
{
  "k": 50,
  "hook_point": "resid_post",
  "hf_repo_id": "the dictionary's original repository",
  "neuronpedia_ids": {"layer0": "NEURONPEDIA_MODEL/NEURONPEDIA_SOURCE"},
  "saelens_release": "EXACT_REGISTRY_RELEASE",
  "saelens_ids": {"layer0": "EXACT_REGISTRY_SAE_ID"}
}
```

Use real published IDs in place of these placeholders. All new keys are optional: omit
`neuronpedia_ids` to resolve through the registry; omit the SAELens keys when MDB already
recognizes the dictionary repository. Single-layer metadata may also use
`metadata: {hook_layer: 0, neuronpedia_id: "model/source"}`.

In Python, the original explicit mapping remains supported:

```python
mapping = {"release/sae_id": {"model": "NEURONPEDIA_MODEL", "source": "NEURONPEDIA_SOURCE"}}
table = symbols.table(run, consumer=consumer, components=[binding], neuronpedia=mapping)
```

If no exact mapping exists, the graph says **Neuronpedia unavailable** with its reason.
Some Qwen-Scope residual releases have no Neuronpedia IDs in the SAELens registry; a
SAELens release alone cannot create those links. Models and dictionaries are never downloaded.
