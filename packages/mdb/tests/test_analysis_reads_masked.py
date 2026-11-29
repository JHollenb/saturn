"""``reads(..., causal=True)`` on a model with a structural attention mask installed outside the
adapter (``bridge.attach_mask``, a pre-hook adding -inf scores): request
``mdb-reads-causal-masked-recorderror``.

Before the fix the stage checks of the what-if raised ``RecordError('a numeric claim needs a
finite number')`` (native ``s`` has -inf where the row model's identity is finite). Now such a
stage is unchecked and the emulated parting is ``unresolved`` with the reason; the native deltas
are still measured. The row model itself does not know the mask (not fixed here)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import mdb  # noqa: E402
from mdb.analysis.measure import bridge  # noqa: E402
from mdb.analysis.measure.reads import reads  # noqa: E402
from mdb.analysis.predict.consumers import Margin  # noqa: E402

PROMPT = [1, 5, 9, 3, 7, 2]


def _masked_llama(dtype):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, head_dim=8,
                      max_position_embeddings=16, attn_implementation="eager",
                      tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg).to(dtype).eval()
    allow = np.repeat(np.tril(np.ones((6, 6), bool))[None], 3, 0)
    for row in (4, 5):                  # rows 4 and 5 read only sources 0, 3 and themselves
        allow[:, row] = False
        allow[:, row, [0, 3, row]] = True
    bridge.attach_mask(model, allow)
    return model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_reads_causal_on_a_masked_model_measures_instead_of_raising(dtype):
    model = _masked_llama(dtype)
    run = mdb.attach(model, project=False).run(PROMPT, prefill=0)
    run.until("t5.logits")
    with torch.no_grad():
        native = model(torch.tensor([PROMPT])).logits[0, -1].float()
    assert float((run.read("t5.logits").reshape(-1).float() - native).abs().max()) < 1e-6
    for source in ("t0", "t1", "t3"):
        out = reads(run, source, consumer=Margin(5, 4, 9), top=3, causal=True).report
        for entry in out["reads"]:
            causal = entry["causal"]
            assert causal["delta"]["authority"] == "measured"
            if causal["verdict"] == "unresolved":
                assert "masked (-inf) entries" in causal["reason"]
            if source == "t1":          # masked out of row 5: zeroing its weight changes nothing
                assert causal["delta"]["value"] == 0.0 and causal["verdict"] != "causal"
