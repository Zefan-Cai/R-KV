"""Fail-fast validation and budget-boundary tests for the Nano-vLLM R1KV compressor.

These tests run on CPU and only import ``nanovllm.layers.rkv``, which depends
on nothing beyond ``math`` and ``torch``: no flash_attn, triton, CUDA, or
distributed initialization is required.
"""
import pytest
import torch

from nanovllm.layers.rkv import R1KV


def make_states(seq_len, kv_heads=2, q_heads=4, head_dim=8, q_len=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    key = torch.randn(1, kv_heads, seq_len, head_dim, generator=generator)
    value = torch.randn(1, kv_heads, seq_len, head_dim, generator=generator)
    query = torch.randn(1, q_heads, q_len, head_dim, generator=generator)
    return key, query, value


def assert_rows_subset(out_rows, in_rows):
    """Assert every row of ``out_rows`` appears somewhere in ``in_rows``."""
    equal = (out_rows.unsqueeze(1) == in_rows.unsqueeze(0)).all(dim=-1)
    assert equal.any(dim=1).all()


@pytest.mark.parametrize(
    "kwargs, param",
    [
        ({"budget": 0}, "budget"),
        ({"budget": -5}, "budget"),
        ({"budget": 1024.0}, "budget"),
        ({"budget": 8, "window_size": 8}, "budget"),
        ({"budget": 4, "window_size": 8}, "budget"),
        ({"budget": -5, "window_size": -10}, "window_size"),
        ({"window_size": 0}, "window_size"),
        ({"window_size": -10}, "window_size"),
        ({"window_size": 8.0}, "window_size"),
        ({"kernel_size": 8}, "kernel_size"),
        ({"kernel_size": 0}, "kernel_size"),
        ({"kernel_size": -3}, "kernel_size"),
        ({"mix_lambda": 1.5}, "mix_lambda"),
        ({"mix_lambda": -0.1}, "mix_lambda"),
        ({"mix_lambda": float("nan")}, "mix_lambda"),
        ({"mix_lambda": float("inf")}, "mix_lambda"),
        ({"retain_ratio": 2.0}, "retain_ratio"),
        ({"retain_ratio": -1.0}, "retain_ratio"),
        ({"retain_ratio": float("nan")}, "retain_ratio"),
        ({"retain_direction": "lst"}, "retain_direction"),
        ({"retain_direction": None}, "retain_direction"),
    ],
)
def test_invalid_config_raises_value_error(kwargs, param):
    with pytest.raises(ValueError) as exc_info:
        R1KV(**kwargs)
    assert param in str(exc_info.value)


@pytest.mark.parametrize(
    "kwargs, pattern",
    [
        ({"kernel_size": 8}, r"kernel_size.*8"),
        ({"retain_direction": "lst"}, r"retain_direction.*'lst'"),
        ({"mix_lambda": float("nan")}, r"mix_lambda.*nan"),
        ({"budget": 4, "window_size": 8}, r"budget must be greater than window_size"),
    ],
)
def test_error_messages_name_parameter_and_echo_value(kwargs, pattern):
    with pytest.raises(ValueError, match=pattern):
        R1KV(**kwargs)


def test_integer_like_objects_are_accepted():
    np = pytest.importorskip("numpy")
    rkv = R1KV(budget=np.int64(16), window_size=np.int32(4), kernel_size=np.int64(3))
    assert rkv.budget == 16
    assert rkv.window_size == 4
    assert rkv.kernel_size == 3


def test_default_and_documented_operating_points_construct():
    R1KV()
    R1KV(
        budget=1024,
        window_size=8,
        kernel_size=7,
        mix_lambda=0.07,
        retain_ratio=0.1,
        retain_direction="last",
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"budget": 9, "window_size": 8},
        {"kernel_size": 1},
        {"mix_lambda": 0.0},
        {"mix_lambda": 1.0},
        {"retain_ratio": 0.0},
        {"retain_ratio": 1.0},
        {"retain_direction": "last"},
        {"retain_direction": "first"},
        {"retain_direction": "last_percent"},
        {"retain_direction": "first_percent"},
    ],
)
def test_boundary_valid_configs_construct_and_run(overrides):
    config = {"budget": 16, "window_size": 4, "kernel_size": 3}
    config.update(overrides)
    rkv = R1KV(**config)
    key, query, value = make_states(seq_len=rkv.budget + 1, q_len=rkv.window_size)
    k_out, v_out = rkv.update_kv(key, query, value)
    assert k_out.shape[-2] == rkv.budget
    assert v_out.shape[-2] == rkv.budget


@pytest.mark.parametrize("seq_len", [5, 16])
def test_update_kv_is_noop_at_or_below_budget(seq_len):
    rkv = R1KV(budget=16, window_size=4, kernel_size=3)
    key, query, value = make_states(seq_len=seq_len, q_len=4)
    k_out, v_out = rkv.update_kv(key, query, value)
    assert k_out is key
    assert v_out is value


def test_update_kv_compresses_to_exact_budget_and_keeps_window():
    budget, window = 16, 4
    rkv = R1KV(budget=budget, window_size=window, kernel_size=3)
    key, query, value = make_states(seq_len=budget + 1, q_len=window)
    k_out, v_out = rkv.update_kv(key, query, value)

    assert k_out.shape == (1, 2, budget, 8)
    assert v_out.shape == (1, 2, budget, 8)
    assert torch.equal(k_out[:, :, -window:], key[:, :, -window:])
    assert torch.equal(v_out[:, :, -window:], value[:, :, -window:])
    for h in range(2):
        assert_rows_subset(k_out[0, h, :-window], key[0, h, :-window])
        assert_rows_subset(v_out[0, h, :-window], value[0, h, :-window])


def test_update_kv_gqa_shape_length_contract():
    budget, window = 16, 4
    rkv = R1KV(budget=budget, window_size=window, kernel_size=3)
    key, query, value = make_states(
        seq_len=budget + 1, kv_heads=2, q_heads=6, head_dim=8, q_len=window
    )
    k_out, v_out = rkv.update_kv(key, query, value)
    assert k_out.shape == (1, 2, budget, 8)
    assert v_out.shape == (1, 2, budget, 8)
    assert torch.equal(k_out[:, :, -window:], key[:, :, -window:])
    assert torch.equal(v_out[:, :, -window:], value[:, :, -window:])
