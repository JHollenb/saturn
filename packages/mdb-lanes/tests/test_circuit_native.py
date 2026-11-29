"""Native first-readout adjoint: re-running layers index.. must reproduce native logits."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from saturn_pub.adapters.decoder import DecoderAdapter, families
from saturn_pub.values import describe

from mdb_lanes.circuit_native import consumer_gradient


def pending(adapter, index):
    """A session whose next pending decoder layer is ``index``, and its own native logits."""
    session = adapter.session([1, 2, 3])
    for _ in range(index + 1):
        session.continue_(1)
    assert session.capture(retain=False).payload["layer"] == index
    branch = session.fork(session.capture(retain=False))
    while branch.capture(retain=False).payload["logits"] is None:
        branch.continue_(1)
    return session, branch.capture(retain=False).payload["logits"]


@pytest.mark.parametrize("family", ["qwen2", "qwen3"])
@pytest.mark.parametrize("index", [0, 2])
def test_rerun_from_layer_matches_native_logits(family, index):
    spec = families()[family]
    config = spec.config_cls(**{**spec.tiny_config, "num_hidden_layers": 4})
    with torch.random.fork_rng():
        torch.manual_seed(17)
        adapter = DecoderAdapter(spec.model_cls(config))
    session, native = pending(adapter, index)
    hidden = session.read("hidden")
    consumer = {"port": "logits", "token": 4, "contrast": 5}
    result, gradient = consumer_gradient(session, consumer)
    # Same CPU ops in the same order as the native step: bit-exact, not merely close.
    assert result["logits"] == describe(native)
    assert result["value"] == float(native[0, 4] - native[0, 5])
    assert gradient.shape == hidden.shape and torch.isfinite(gradient).all()
    assert result["hidden_gradient"]["shape"] == list(hidden.shape)
    assert result["gradient_norm"] == pytest.approx(float(gradient.double().norm()))
    assert result["gradient_norm"] > 0
    width = config.intermediate_size
    for name in ("neuron_product_partials", "neuron_activity_projection"):
        assert result[name].shape == (width,) and torch.isfinite(result[name]).all()
