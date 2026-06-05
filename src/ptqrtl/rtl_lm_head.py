from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .quant import dequantize_dot_acc, symmetric_quantize
from .rtl_mac import run_mac8_dot_product


@dataclass(frozen=True)
class RtlCandidateScore:
    token_id: int
    token_text: str
    acc_int32: int
    score: float
    hidden_scale: float
    weight_scale: float


def score_lm_head_candidates_with_rtl(
    hidden_fp32: np.ndarray,
    lm_head_weight_fp32: np.ndarray,
    candidate_token_ids: list[int],
    tokenizer,
    work_root: str | Path = "artifacts/runtime/rtl_lm_head",
    rebuild_first: bool = False,
    verbose: bool = False,
) -> list[RtlCandidateScore]:
    """Score selected lm_head rows with the RTL MAC8 dot-product accelerator.

    This computes candidate logits as:

        hidden[last] dot lm_head_weight[token_id]

    The multiplication/accumulation itself is executed by SystemVerilog through
    cocotb. Python handles quantization, scaling, and candidate selection.
    """

    hidden = np.asarray(hidden_fp32, dtype=np.float32).reshape(-1)
    weights = np.asarray(lm_head_weight_fp32, dtype=np.float32)
    if weights.ndim != 2:
        raise ValueError(f"lm_head_weight_fp32 must be 2D, got {weights.shape}")
    if weights.shape[1] != hidden.shape[0]:
        raise ValueError(f"hidden dim mismatch: hidden={hidden.shape}, weights={weights.shape}")

    q_hidden = symmetric_quantize(hidden, num_bits=8)
    scores: list[RtlCandidateScore] = []

    for index, token_id in enumerate(candidate_token_ids):
        token_id = int(token_id)
        q_weight = symmetric_quantize(weights[token_id], num_bits=8)
        vector_dir = Path(work_root) / f"candidate_{index:03d}_token_{token_id}"
        acc = run_mac8_dot_product(
            q_hidden.q,
            q_weight.q,
            vector_dir=vector_dir,
            results_xml=f"sim/outputs/cocotb_lm_head_candidate_{index:03d}.xml",
            rebuild=rebuild_first and index == 0,
            verbose=verbose,
        )
        score = dequantize_dot_acc(acc, q_hidden.scale, q_weight.scale)
        scores.append(
            RtlCandidateScore(
                token_id=token_id,
                token_text=tokenizer.decode([token_id]),
                acc_int32=acc,
                score=score,
                hidden_scale=q_hidden.scale,
                weight_scale=q_weight.scale,
            )
        )

    return sorted(scores, key=lambda item: item.score, reverse=True)
