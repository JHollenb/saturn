"""mdb.analysis.measure.bridge on a tiny random Llama: functional forward = HF (masked and causal),
transplant and paired mechanics, bridge_verdict runs end to end."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from mdb.analysis.measure import bridge as B  # noqa: E402


def tiny(seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=4, head_dim=8, max_position_embeddings=16,
                      attn_implementation="eager", tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).float().eval()


def allow(T=6, L=3):
    a = np.repeat(np.tril(np.ones((T, T), bool))[None], L, 0)
    for r in (4, 5):
        a[:, r] = False
        a[:, r, [0, 3, r]] = True
    return a


@pytest.mark.parametrize("masked", [False, True])
def test_fwd_matches_hf(masked):
    m = tiny()
    al = allow() if masked else None
    if masked:
        B.attach_mask(m, al)
    ids = torch.randint(0, 40, (5, 6))
    with torch.no_grad():
        ref = m(ids).logits
    out = B.Fwd(m, al)(ids)
    assert (out - ref).abs().max() < 1e-4


def test_transplant_final_residual_moves_all_and_paired_is_content():
    m = tiny()
    f = B.Fwd(m)
    base, donor = torch.randint(0, 40, (8, 6)), torch.randint(0, 40, (8, 6))
    y = f(base)[:, [5]].argmax(-1).numpy()
    yd = f(donor)[:, [5]].argmax(-1).numpy()
    keep = (y != yd)[:, 0]
    r = B.transplant(f, base[keep], donor[keep], "t5.h3", [5], y[keep], yd[keep])
    assert r["transfer"][0] == 1.0
    p = B.paired(f, base[keep], donor[keep], "t5.h3", [5], y[keep], yd[keep])
    assert p["ratio"] is None or abs(p["ratio"] - 1.0) < 1e-4


def test_bridge_verdict_runs():
    m = tiny()
    f = B.Fwd(m, allow())
    rng = np.random.default_rng(0)
    x = np.repeat(np.arange(16), 2)
    b = x % 8
    ans = np.stack([b % 4, b // 2], 1)
    ids = torch.as_tensor(np.stack([np.zeros(32, int), rng.integers(10, 12, 32), x + 20, np.full(32, 1),
                                    np.full(32, 2), np.full(32, 3)], 1))
    ytok = np.stack([ans[:, 0], 4 + ans[:, 1]], 1)
    out = B.bridge_verdict(f, ids, x, b, ans, ytok, [4, 5], ["t3.h1", "t3.L1.v0"], n_donors=2)
    assert set(out["sites"]) == {"t3.h1", "t3.L1.v0"}
    assert all(s["verdict"] in {"not read", "side by side", "abstract", "joint answers", "mixed"}
               for s in out["sites"].values())
