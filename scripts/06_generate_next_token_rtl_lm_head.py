from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptqrtl.rtl_lm_head import RtlCandidateScore, score_lm_head_candidates_with_rtl


DEFAULT_PROMPT = "The meaning of life is"


@dataclass(frozen=True)
class GenerationStep:
    index: int
    fp32_token_id: int
    fp32_token_text: str
    rtl_token_id: int
    rtl_token_text: str
    rtl_score: float
    rtl_candidates: list[RtlCandidateScore]


def _load_torch_transformers():
    try:
        import torch
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast
        from transformers.utils import logging as transformers_logging
    except ImportError as exc:
        raise SystemExit(
            "This script requires torch and transformers. Install them with:\n"
            "  py -3.13 -m pip install -r requirements-gpt2.txt"
        ) from exc
    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    return torch, GPT2LMHeadModel, GPT2TokenizerFast


def _load_model_and_tokenizer(model_name: str, GPT2LMHeadModel, GPT2TokenizerFast):
    """Prefer cached local files, then fall back to online loading."""

    try:
        tokenizer = GPT2TokenizerFast.from_pretrained(model_name, local_files_only=True)
        model = GPT2LMHeadModel.from_pretrained(
            model_name,
            use_safetensors=False,
            local_files_only=True,
        )
        return tokenizer, model
    except Exception:
        tokenizer = GPT2TokenizerFast.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name, use_safetensors=False)
        return tokenizer, model


def _should_stop(tokenizer, token_id: int, generated_text: str, stop_on_sentence_end: bool) -> bool:
    if token_id == tokenizer.eos_token_id:
        return True
    if stop_on_sentence_end and generated_text.rstrip().endswith((".", "!", "?")):
        return True
    return False


def _apply_repetition_penalty_to_logits(logits, generated_ids, repetition_penalty: float):
    if repetition_penalty <= 1.0:
        return logits

    adjusted = logits.clone()
    for token_id in set(int(x) for x in generated_ids.reshape(-1).tolist()):
        if adjusted[token_id] > 0:
            adjusted[token_id] = adjusted[token_id] / repetition_penalty
        else:
            adjusted[token_id] = adjusted[token_id] * repetition_penalty
    return adjusted


def _apply_repetition_penalty_to_score(score: float, token_id: int, generated_ids, repetition_penalty: float) -> float:
    if repetition_penalty <= 1.0:
        return score
    seen = set(int(x) for x in generated_ids.reshape(-1).tolist())
    if token_id not in seen:
        return score
    return score / repetition_penalty if score > 0 else score * repetition_penalty


def _fp32_greedy_generate(model, tokenizer, torch, prompt: str, max_new_tokens: int, repetition_penalty: float):
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"]
    generated = input_ids.clone()
    steps = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            out = model(input_ids=generated)
            logits = out.logits[0, -1, :]
            logits = _apply_repetition_penalty_to_logits(logits, generated, repetition_penalty)
            token_id = int(torch.argmax(logits).item())
            token_text = tokenizer.decode([token_id])
            generated = torch.cat([generated, torch.tensor([[token_id]], dtype=generated.dtype)], dim=1)
            text = tokenizer.decode(generated[0], skip_special_tokens=True)
            steps.append((step + 1, token_id, token_text))
            if _should_stop(tokenizer, token_id, text, stop_on_sentence_end=True):
                break

    return tokenizer.decode(generated[0], skip_special_tokens=True), steps


def _rtl_lm_head_generate(
    model,
    tokenizer,
    torch,
    prompt: str,
    max_new_tokens: int,
    candidate_top_k: int,
    stop_on_sentence_end: bool,
    repetition_penalty: float,
    verbose_rtl: bool,
):
    generated = tokenizer(prompt, return_tensors="pt")["input_ids"]
    lm_head_weight = model.lm_head.weight.detach().cpu().numpy()
    steps: list[GenerationStep] = []

    with torch.no_grad():
        for step in range(max_new_tokens):
            transformer_out = model.transformer(input_ids=generated)
            hidden_tensor = transformer_out.last_hidden_state[0, -1, :]
            hidden = hidden_tensor.detach().cpu().numpy()

            fp32_logits = model.lm_head(hidden_tensor)
            fp32_logits = _apply_repetition_penalty_to_logits(fp32_logits, generated, repetition_penalty)
            top = torch.topk(fp32_logits, k=candidate_top_k)
            candidate_token_ids = [int(token_id) for token_id in top.indices.detach().cpu().tolist()]
            fp32_token_id = int(top.indices[0].item())
            fp32_token_text = tokenizer.decode([fp32_token_id])

            rtl_scores = score_lm_head_candidates_with_rtl(
                hidden_fp32=hidden,
                lm_head_weight_fp32=lm_head_weight,
                candidate_token_ids=candidate_token_ids,
                tokenizer=tokenizer,
                work_root=Path("artifacts/runtime/rtl_generation") / f"step_{step + 1:03d}",
                rebuild_first=step == 0,
                verbose=verbose_rtl,
            )
            adjusted_scores = [
                (
                    _apply_repetition_penalty_to_score(
                        item.score,
                        item.token_id,
                        generated,
                        repetition_penalty,
                    ),
                    item,
                )
                for item in rtl_scores
            ]
            selected_score, selected = max(adjusted_scores, key=lambda pair: pair[0])
            generated = torch.cat(
                [generated, torch.tensor([[selected.token_id]], dtype=generated.dtype)], dim=1
            )
            text = tokenizer.decode(generated[0], skip_special_tokens=True)

            steps.append(
                GenerationStep(
                    index=step + 1,
                    fp32_token_id=fp32_token_id,
                    fp32_token_text=fp32_token_text,
                    rtl_token_id=selected.token_id,
                    rtl_token_text=selected.token_text,
                    rtl_score=selected_score,
                    rtl_candidates=rtl_scores,
                )
            )

            if _should_stop(tokenizer, selected.token_id, text, stop_on_sentence_end):
                break

    return tokenizer.decode(generated[0], skip_special_tokens=True), steps


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive GPT-style generation demo. Python runs the Transformer body; "
            "selected lm_head multiplications are computed by SystemVerilog RTL."
        )
    )
    parser.add_argument("--model-name", default="gpt2")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--candidate-top-k", type=int, default=5)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.15,
        help="Penalty applied to repeated tokens in both FP32 and RTL-assisted decoding.",
    )
    parser.add_argument("--no-stop-on-sentence-end", action="store_true")
    parser.add_argument("--verbose-rtl", action="store_true")
    args = parser.parse_args()

    prompt = args.prompt
    if prompt is None:
        prompt = input(f"Prompt [{DEFAULT_PROMPT}]: ").strip() or DEFAULT_PROMPT

    torch, GPT2LMHeadModel, GPT2TokenizerFast = _load_torch_transformers()
    tokenizer, model = _load_model_and_tokenizer(args.model_name, GPT2LMHeadModel, GPT2TokenizerFast)
    model.eval()

    print(f"\nModel: {args.model_name}")
    print(f"Prompt: {prompt!r}")
    print(
        "RTL mode: INT8 hidden/weight, "
        f"64-bit packed MAC8, top-{args.candidate_top_k} candidates, "
        f"repetition_penalty={args.repetition_penalty}\n"
    )

    fp32_text, fp32_steps = _fp32_greedy_generate(
        model=model,
        tokenizer=tokenizer,
        torch=torch,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=args.repetition_penalty,
    )

    rtl_text, rtl_steps = _rtl_lm_head_generate(
        model=model,
        tokenizer=tokenizer,
        torch=torch,
        prompt=prompt,
        max_new_tokens=args.max_new_tokens,
        candidate_top_k=args.candidate_top_k,
        stop_on_sentence_end=not args.no_stop_on_sentence_end,
        repetition_penalty=args.repetition_penalty,
        verbose_rtl=args.verbose_rtl,
    )

    print("FP32 GPT result:")
    print(fp32_text)
    print("\nQuantized + RTL result:")
    print(rtl_text)

    print("\nStep comparison:")
    print("step | fp32 token        | rtl token         | rtl score")
    print("-----+-------------------+-------------------+-----------")
    for item in rtl_steps:
        print(
            f"{item.index:>4} | "
            f"{item.fp32_token_text!r:<17.17s} | "
            f"{item.rtl_token_text!r:<17.17s} | "
            f"{item.rtl_score: .6f}"
        )

    print(
        "\nNote: RTL generation scores only the FP32 top-k candidate tokens at each step. "
        "The Transformer body still runs in Python."
    )


if __name__ == "__main__":
    main()
