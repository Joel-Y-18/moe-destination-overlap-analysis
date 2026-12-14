import json

import numpy as np
import pytest

from moe_overlap import traces

# Format as documented on the dataset card: element 0 = prefill (per layer a
# [prompt_tokens, top_k] matrix, null for dense layers), then one element per
# generated token.
CARD_EXAMPLE = [
    {"1": None, "2": [[1, 2], [3, 5], [20, 7]], "3": [[25, 8], [19, 20], [8, 16]]},
    {"1": None, "2": [[1, 24]], "3": [[23, 5]]},
    {"1": None, "2": [[3, 4]], "3": [[2, 15]]},
    {"1": None, "2": [[12, 11]], "3": [[20, 8]]},
]


def test_parse_card_example():
    t = traces.parse(CARD_EXAMPLE)
    assert t.moe_layers.tolist() == [2, 3]
    assert t.prefill.shape == (2, 3, 2) and t.decode.shape == (2, 3, 2)
    assert t.prefill[1, 2].tolist() == [8, 16]
    assert t.decode[0, :, 0].tolist() == [1, 3, 12]
    assert traces.check(t, n_experts=32, top_k=2) == []
    assert any("n_experts" in p for p in traces.check(t, n_experts=16, top_k=2))
    assert any("top_k" in p for p in traces.check(t, n_experts=32, top_k=8))


def test_incomplete_final_decode_step_is_dropped():
    truncated = CARD_EXAMPLE + [{"1": None, "2": [[9, 10]]}]  # layer 3 missing in the last step
    t = traces.parse(truncated)
    assert t.dropped_last_step and t.decode.shape == (2, 3, 2)
    assert not traces.parse(CARD_EXAMPLE).dropped_last_step
    with pytest.raises(traces.TraceFormatError):  # an incomplete step before the end is an error
        traces.parse(CARD_EXAMPLE[:2] + [{"1": None, "2": [[9, 10]]}] + CARD_EXAMPLE[2:])


def test_parse_rejects_inconsistent_decode():
    bad = [CARD_EXAMPLE[0], {"1": None, "2": [[1, 2, 3]], "3": [[1, 2]]}]
    with pytest.raises(traces.TraceFormatError):
        traces.parse(bad)


def test_load_uses_cache(tmp_path):
    src = tmp_path / "req.json"
    src.write_text(json.dumps(CARD_EXAMPLE))
    cache = tmp_path / "cache"
    a = traces.load(src, cache, rel="m/b/s/req.json")
    assert (cache / "m/b/s/req.json.npz").exists()
    b = traces.load(src, cache, rel="m/b/s/req.json")
    assert np.array_equal(a.prefill, b.prefill) and np.array_equal(a.decode, b.decode)
