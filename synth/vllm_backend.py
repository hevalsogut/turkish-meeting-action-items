"""vLLM backend (Colab GPU only; never imported by the tests).

Generator: Qwen/Qwen3.8-27B (Apache-2.0). BF16 weights are ~56 GB: they fit the Colab G4 (RTX PRO
6000, 96 GB) and an 80 GB A100. On a 40 GB A100 the official FP8 checkpoint
(Qwen/Qwen3.8-27B-FP8, also Apache-2.0, ~30 GB) is used; on Ampere vLLM runs FP8 as weight-only
(Marlin kernels), which is slower but fine for 1,000 short conversations.
Thinking is switched off through the chat template (enable_thinking=False), and every request is
constrained to the answer's JSON schema.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

MODEL_BF16 = "Qwen/Qwen3.8-27B"
MODEL_FP8 = "Qwen/Qwen3.8-27B-FP8"
BF16_MIN_VRAM_GB = 75

# Sequences vLLM runs at once. Its default (256) does not start on a 40 GB A100 with the FP8
# checkpoint: Qwen3.8's linear-attention layers need one Mamba-style state block per running
# sequence, and only ~62 fit ("max_num_seqs (256) exceeds available Mamba cache blocks (62)").
# 32 starts on 40 GB; raise it on bigger GPUs for speed (--max-num-seqs or SYNTH_MAX_NUM_SEQS).
DEFAULT_MAX_NUM_SEQS = 32
MAX_NUM_SEQS_ENV = "SYNTH_MAX_NUM_SEQS"


def resolve_max_num_seqs(value: int | None = None) -> int:
    """The explicit value (CLI flag), else the SYNTH_MAX_NUM_SEQS environment variable, else 32."""
    if value is None:
        env = os.environ.get(MAX_NUM_SEQS_ENV, "").strip()
        if env:
            try:
                value = int(env)
            except ValueError:
                raise ValueError(f"{MAX_NUM_SEQS_ENV} must be a whole number, got {env!r}") from None
    value = DEFAULT_MAX_NUM_SEQS if value is None else value
    if value < 1:
        raise ValueError(f"max_num_seqs must be at least 1, got {value}")
    return value


def pick_model(vram_gb: float) -> str:
    return MODEL_BF16 if vram_gb >= BF16_MIN_VRAM_GB else MODEL_FP8


def gpu_vram_gb() -> float:
    import torch

    return torch.cuda.get_device_properties(0).total_memory / 1e9


def _structured(schema: dict):
    """The JSON-schema constraint in whichever form this vLLM version takes."""
    try:  # vLLM >= 0.11
        from vllm.sampling_params import StructuredOutputsParams

        return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:  # older vLLM
        from vllm.sampling_params import GuidedDecodingParams

        return {"guided_decoding": GuidedDecodingParams(json=schema)}


class VLLMBackend:
    def __init__(
        self, model: str | None = None, max_model_len: int = 8192, gpu_memory_utilization: float = 0.90,
        max_num_seqs: int | None = None, **llm_kwargs,
    ):
        from vllm import LLM

        self.name = model or pick_model(gpu_vram_gb())
        self.max_num_seqs = resolve_max_num_seqs(max_num_seqs)
        kwargs = {"limit_mm_per_prompt": {"image": 0, "video": 0}, **llm_kwargs}  # text only: no vision memory
        self.llm = LLM(
            model=self.name, max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
            max_num_seqs=self.max_num_seqs, seed=0, **kwargs,
        )

    def chat(
        self, conversations: Sequence[list[dict]], *, schema: dict, temperature: float, top_p: float,
        seeds: Sequence[int], max_tokens: int,
    ) -> list[tuple[str, str]]:
        from vllm import SamplingParams

        constraint = _structured(schema)
        params = [
            SamplingParams(temperature=temperature, top_p=top_p, seed=s, max_tokens=max_tokens, **constraint)
            for s in seeds
        ]
        outs = self.llm.chat(list(conversations), params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
        return [(o.outputs[0].text, o.outputs[0].finish_reason or "") for o in outs]
