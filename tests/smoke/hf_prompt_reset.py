"""CPU regression for #67. Run with python tests/smoke/hf_prompt_reset.py."""

import sys
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "HuggingFace"))
from rkv.monkeypatch import replace_llama


def check_prompt_reset(prefill):
    replace_llama(
        {
            "method": "rkv",
            "method_config": {"budget": 16, "window_size": 8},
            "compression": prefill,
            "update_kv": True,
        }
    )
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            pad_token_id=0,
            divide_method="step_length",
            divide_length=8,
            compression_content="all",
        )
    ).eval()
    flags = []

    def record_flags(module, args):
        flags.append([layer.self_attn.config.compression for layer in module.layers])

    model.model.register_forward_pre_hook(record_flags)
    prompt = torch.arange(1, 22).unsqueeze(0)
    for _ in range(2):
        flags.clear()
        model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=False,
            min_new_tokens=5,
            max_new_tokens=5,
        )
        # Prefill reads 21 tokens. The fourth decode step follows token 24.
        expected = [prefill, False, False, False, True]
        assert flags == [[flag] * 2 for flag in expected], flags
        assert model.length == 25, model.length


if __name__ == "__main__":
    torch.manual_seed(0)
    check_prompt_reset(None)
    check_prompt_reset(False)
