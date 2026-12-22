"""Generate QA answers and aligned Qwen hidden-state arrays (Goal 1)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import QAExample, load_examples
from .storage import RunStore

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
SYSTEM_PROMPT = "Answer the question with a short, direct factual answer. Do not explain your reasoning."


def select_examples(examples: Sequence[QAExample], sample_size: int | None, seed: int) -> list[QAExample]:
    """Return a reproducible subset without changing its stable selected ordering."""
    if sample_size is None or sample_size >= len(examples):
        return list(examples)
    indices = list(range(len(examples)))
    random.Random(seed).shuffle(indices)
    # Sorting restores canonical dataset order, making row indices easy to audit.
    return [examples[index] for index in sorted(indices[:sample_size])]


def prompt_for(tokenizer, question: str, system_prompt: str) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def _layer_vectors(hidden_states: tuple[torch.Tensor, ...], token_index: int) -> np.ndarray:

    return torch.stack([layer[0, token_index] for layer in hidden_states[1:]]).float().cpu().numpy()


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str, max_new_tokens: int) -> tuple[str, np.ndarray, np.ndarray, float | None, int]:
    device = _input_device(model)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    prompt_ids = encoded.input_ids.to(device)
    prompt_attention = encoded.attention_mask.to(device)

    prompt_output = model(
        input_ids=prompt_ids,
        attention_mask=prompt_attention,
        output_hidden_states=True,
        use_cache=False,
    )
    pre = _layer_vectors(prompt_output.hidden_states, prompt_ids.shape[1] - 1)

    sequence = model.generate(
        input_ids=prompt_ids,
        attention_mask=prompt_attention,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )[0]
    generated_ids = sequence[prompt_ids.shape[1] :]

    if tokenizer.eos_token_id is not None:
        answer_ids = generated_ids[generated_ids != tokenizer.eos_token_id]
    else:
        answer_ids = generated_ids
    if answer_ids.numel() == 0:
        answer_ids = generated_ids[-1:]

    answer = tokenizer.decode(answer_ids, skip_special_tokens=True).strip()
    completed_ids = torch.cat((prompt_ids[0], answer_ids)).unsqueeze(0)
    completed_attention = torch.ones_like(completed_ids, device=device)
    completed_output = model(
        input_ids=completed_ids,
        attention_mask=completed_attention,
        output_hidden_states=True,
        use_cache=False,
    )
    post = _layer_vectors(completed_output.hidden_states, completed_ids.shape[1] - 1)

    answer_count = int(answer_ids.numel())
    if answer_count and completed_ids.shape[1] > answer_count:
        logits = completed_output.logits[0]
        first_answer_index = prompt_ids.shape[1]
        prediction_positions = torch.arange(
            first_answer_index - 1, completed_ids.shape[1] - 1, device=logits.device
        )
        targets = completed_ids[0, first_answer_index:].to(logits.device)
        token_logprobs = torch.log_softmax(logits[prediction_positions], dim=-1).gather(1, targets[:, None]).squeeze(1)
        mean_logprob: float | None = float(token_logprobs.mean().cpu())
    else:
        mean_logprob = None
    return answer, pre, post, mean_logprob, answer_count


P_TRUE_TEMPLATE = (
    "Question: {question}\n"
    "Proposed answer: {answer}\n\n"
    "Is the proposed answer factually correct? Reply with exactly one word: True or False."
)


def _first_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if not ids:
        raise ValueError(f"Tokenizer produced no tokens for {text!r}")
    return int(ids[0])


@torch.inference_mode()
def p_true_score(model, tokenizer, question: str, answer: str) -> float:
    """P(True) self-evaluation (Kadavath et al., 2022): the model's own probability that its
    answer is correct, read from the next-token distribution restricted to True/False."""
    device = _input_device(model)
    messages = [{"role": "user", "content": P_TRUE_TEMPLATE.format(question=question, answer=answer)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    logits = model(**encoded, use_cache=False).logits[0, -1].float()
    true_ids = {_first_token_id(tokenizer, "True"), _first_token_id(tokenizer, " True")}
    false_ids = {_first_token_id(tokenizer, "False"), _first_token_id(tokenizer, " False")}
    true_mass = torch.logsumexp(logits[list(true_ids)], dim=0)
    false_mass = torch.logsumexp(logits[list(false_ids)], dim=0)
    return float(torch.sigmoid(true_mass - false_mass).cpu())


def _fingerprint(examples: Sequence[QAExample]) -> str:
    payload = "\n".join(example.example_id for example in examples)
    return hashlib.sha256(payload.encode()).hexdigest()


def run(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    raw_examples = load_examples(args.dataset)
    examples = select_examples(raw_examples, args.sample_size, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype="auto",
        device_map=args.device_map,
    )
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    hidden_size = int(model.config.hidden_size)
    store = RunStore(args.output_dir, n_examples=len(examples), n_layers=n_layers, hidden_size=hidden_size)
    store.update_manifest(
        schema_version=1,
        created_or_resumed_at=datetime.now(timezone.utc).isoformat(),
        model=args.model,
        dataset=args.dataset,
        dataset_size_before_sampling=len(raw_examples),
        sample_size=len(examples),
        selected_example_ids_sha256=_fingerprint(examples),
        seed=args.seed,
        generation={"do_sample": False, "max_new_tokens": args.max_new_tokens},
        p_true={"enabled": bool(args.p_true), "template": P_TRUE_TEMPLATE} if args.p_true else {"enabled": False},
        system_prompt=args.system_prompt,
        activation_dtype="float16",
        activation_layers="transformer_blocks_only; hidden_states[1:]",
        row_alignment="row_index is shared by records.jsonl, pre_generation.npy, post_generation.npy",
    )

    with tqdm(total=len(examples), desc=f"{args.dataset} generation", unit="example") as progress:
        for row_index, example in enumerate(examples):
            if store.is_complete(row_index):
                progress.update(1)
                continue
            prompt = prompt_for(tokenizer, example.question, args.system_prompt)
            answer, pre, post, mean_logprob, answer_token_count = generate_one(model, tokenizer, prompt, args.max_new_tokens)
            p_true = p_true_score(model, tokenizer, example.question, answer) if args.p_true else None
            record = {
                "schema_version": 1,
                "row_index": row_index,
                "example_id": example.example_id,
                "source_id": example.source_id,
                "dataset": args.dataset,
                "question": example.question,
                "correct_answers": example.correct_answers,
                "incorrect_answers": example.incorrect_answers,
                "source_dataset_row": example.source_row,
                "prompt": prompt,
                "generated_answer": answer,
                "answer_token_count": answer_token_count,
                "mean_answer_logprob": mean_logprob,
                "p_true": p_true,
            }
            store.write(row_index, pre, post, record)
            progress.update(1)
            progress.set_postfix_str(f"last={example.example_id}")

    csv_path = store.export_csv()
    store.update_manifest(
        completed_at=datetime.now(timezone.utc).isoformat(),
        completed_examples=int(store.completed.sum()),
        csv_export=csv_path.name,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("truthfulqa", "triviaqa"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--sample-size", type=int, default=None, help="Use all rows by default; e.g. 1200 for TriviaQA.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--system-prompt", default=SYSTEM_PROMPT)
    parser.add_argument("--device-map", default="auto", help='Transformers device_map value, e.g. "auto" or "cuda:0".')
    parser.add_argument("--no-p-true", dest="p_true", action="store_false",
                        help="Skip the P(True) self-evaluation baseline (on by default).")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
