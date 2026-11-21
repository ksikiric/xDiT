from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from xfuser.model_executor.models.transformers import transformer_wan


def test_wan_self_attention_dispatches_to_dedicated_a2a_path():
    processor = transformer_wan.xFuserWanAttnProcessor()
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a", return_value=expected) as a2a,
        mock.patch.object(processor, "_call_standard") as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    a2a.assert_called_once()
    standard.assert_not_called()


def test_wan_cross_attention_stays_on_standard_path():
    processor = transformer_wan.xFuserWanAttnProcessor(is_cross_attention=True)
    hidden_states = torch.empty(1)
    expected = object()

    with (
        mock.patch.object(transformer_wan, "get_fused_a2a_mode", return_value=1),
        mock.patch.object(processor, "_call_attention_a2a") as a2a,
        mock.patch.object(processor, "_call_standard", return_value=expected) as standard,
    ):
        result = processor(object(), hidden_states)

    assert result is expected
    standard.assert_called_once()
    a2a.assert_not_called()


def test_wan_a2a_does_not_fall_back_without_flydsl_preprocessing():
    processor = transformer_wan.xFuserWanAttnProcessor()
    attn = SimpleNamespace(add_k_proj=None)

    with (
        mock.patch.object(transformer_wan, "_HAS_FLYDSL", False),
        pytest.raises(RuntimeError, match="requires the Wan FlyDSL preprocessing path"),
    ):
        processor._call_attention_a2a(
            attn,
            torch.empty(1),
            None,
            (torch.empty(1), torch.empty(1)),
        )


class _Projection:
    """A fused Q/K/V projection of 2 heads of 128."""

    in_features, out_features = 16, 768

    def __init__(self):
        self.bias = torch.zeros(self.out_features)


class _Int8Projection(_Projection):
    """On AITER's INT8 GEMM."""

    def __init__(self):
        super().__init__()
        self.weight_int8 = torch.zeros(1, dtype=torch.int8)
        self.weight_scale = torch.ones(self.out_features)


class _HostProjection(_Projection):
    """Packed for the A6W6 monokernel host."""

    def __init__(self):
        super().__init__()
        self.weight_packed_host = torch.zeros(1, dtype=torch.uint8)
        self.weight_scale_host = torch.zeros(1, dtype=torch.uint8)


def _monokernel_layer(monkeypatch, projection, monokernel):
    """A fused Wan self-attention under Attention A2A, with --monokernel set or not."""
    monkeypatch.setattr(transformer_wan, "xFuserAiterInt8Linear", _Int8Projection)
    monkeypatch.setattr(transformer_wan, "xFuserMXFP6Linear", _HostProjection)
    monkeypatch.setattr(transformer_wan, "_HAS_FLYDSL", True)
    monkeypatch.setattr(transformer_wan, "get_ulysses_parallel_world_size", lambda: 8)
    monkeypatch.setattr(transformer_wan, "get_ring_parallel_world_size", lambda: 1)
    runtime_config = SimpleNamespace(use_sparseattn_head_balance=False, monokernel=monokernel)
    monkeypatch.setattr(transformer_wan, "get_runtime_state", lambda: SimpleNamespace(runtime_config=runtime_config))
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_hadamard_placement", lambda: "preprocess")
    monkeypatch.setattr(transformer_wan, "get_fused_a2a_profile", lambda: "e4m3-e4m3")
    monkeypatch.setattr(transformer_wan, "monokernel_profiles", lambda: ("e4m3-e4m3",))
    monkeypatch.setattr(transformer_wan, "use_fused_a2a_interleave", lambda: False)
    norm = SimpleNamespace(eps=1e-6, weight=torch.ones(256))
    return SimpleNamespace(
        add_k_proj=None, fused_projections=True, heads=2, to_qkv=projection, norm_q=norm, norm_k=norm
    )


_ROTARY = (torch.ones(1, 4, 1, 128), torch.zeros(1, 4, 1, 128))


@pytest.mark.parametrize(("projection", "gemm"), [(_Int8Projection, "int8"), (_HostProjection, "a6w6")])
def test_wan_self_attention_runs_the_monokernel_with_wans_prep(monkeypatch, projection, gemm):
    attn = _monokernel_layer(monkeypatch, projection(), monokernel=True)
    processor = transformer_wan.xFuserWanAttnProcessor()
    calls = []

    def monokernel_attention(*args):
        calls.append(args)
        return torch.zeros(1, 32, 1, 128)

    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", monokernel_attention)
    monkeypatch.setattr(transformer_wan, "_ft_c_output_all_to_all", lambda output: output)
    monkeypatch.setattr(processor, "_finish_attention", lambda attn, output, dtype: output)

    processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)

    (args,) = calls
    assert args[0].shape == (4, 16)
    assert args[4][0] is attn.norm_q.weight and args[4][1] is attn.norm_k.weight
    assert args[5].shape == (4, 128)
    assert args[6:11] == (2, "rms_across_heads", "interleaved", True, 1e-6)
    assert args[-2:] == ("e4m3-e4m3", gemm)


def test_wan_self_attention_keeps_the_a2a_path_without_monokernel(monkeypatch):
    attn = _monokernel_layer(monkeypatch, _HostProjection(), monokernel=False)
    processor = transformer_wan.xFuserWanAttnProcessor()
    monkeypatch.setattr(torch.ops.xfuser, "monokernel_attention", mock.Mock(side_effect=AssertionError))
    monkeypatch.setattr(processor, "_get_qkv_projections", mock.Mock(side_effect=RuntimeError("A2A path")))

    with pytest.raises(RuntimeError, match="A2A path"):
        processor._call_attention_a2a(attn, torch.zeros(1, 4, 16), None, _ROTARY)
