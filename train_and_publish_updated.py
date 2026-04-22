"""
Train a multi-task LoRA checkpoint with GSM8K, filtered Tulu, and filtered Python code data.
"""

import argparse
import json
import os
import random
import re
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import tinker
from datasets import load_dataset
from tinker import types
from tinker_cookbook import model_info, renderers
from tinker_cookbook.supervised.data import conversation_to_datum
from tinker_cookbook.tokenizer_utils import get_tokenizer

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))

IFEVAL_KEYWORDS = [
    "include", "contain", "exactly", "at least", "at most", "no more than",
    "fewer than", "paragraph", "sentence", "word", "bullet", "list", "json",
    "format", "uppercase", "lowercase", "keyword", "start with", "end with",
    "do not", "don't", "avoid", "repeat", "title", "answer in", "must",
]

CODE_KEYWORDS = [
    "python", "def ", "function", "complete the function", "write a function",
    "return", "docstring", "list[int]", "list[str]", "algorithm",
]


def text_of(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return str(x)


def normalize_role(role: str) -> str:
    role = role.lower().strip()
    if role in {"human", "user", "prompt"}:
        return "user"
    if role in {"gpt", "assistant", "model", "response"}:
        return "assistant"
    if role == "system":
        return "system"
    return role


def message_content(msg: Dict[str, Any]) -> str:
    for key in ["content", "text", "value"]:
        if key in msg and msg[key] is not None:
            return text_of(msg[key]).strip()
    return ""


def conversation_from_messages(messages: Any) -> Optional[List[Dict[str, str]]]:
    if not isinstance(messages, list):
        return None

    convo = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = normalize_role(text_of(msg.get("role") or msg.get("from") or msg.get("speaker")))
        content = message_content(msg)
        if role in {"user", "assistant", "system"} and content:
            convo.append({"role": role, "content": content})

    convo = [m for m in convo if m["role"] != "system"]
    if len(convo) < 2:
        return None
    if not any(m["role"] == "assistant" for m in convo):
        return None
    while convo and convo[0]["role"] != "user":
        convo.pop(0)
    return convo if len(convo) >= 2 else None


def conversation_from_prompt_response(record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    prompt_keys = ["prompt", "instruction", "input", "question", "problem", "query"]
    response_keys = ["response", "output", "answer", "solution", "completion", "chosen"]

    prompt = None
    response = None

    for key in prompt_keys:
        if key in record and text_of(record[key]).strip():
            prompt = text_of(record[key]).strip()
            break

    for key in response_keys:
        if key in record and text_of(record[key]).strip():
            response = text_of(record[key]).strip()
            break

    if prompt and response:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    return None


def generic_conversation(record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    for key in ["messages", "conversations", "dialogue"]:
        if key in record:
            convo = conversation_from_messages(record[key])
            if convo:
                return convo
    return conversation_from_prompt_response(record)


def gsm8k_conversation(record: Dict[str, Any]) -> Optional[List[Dict[str, str]]]:
    question = text_of(record.get("question")).strip()
    answer = text_of(record.get("answer")).strip()
    if not question or not answer:
        return None
    if "####" not in answer:
        match = re.findall(r"-?\d+(?:\.\d+)?", answer.replace(",", ""))
        if match:
            answer = f"{answer}\n#### {match[-1]}"
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": f"Let's solve this step by step.\n\n{answer}"},
    ]


def joined_text(convo: List[Dict[str, str]]) -> str:
    return "\n".join(m["content"] for m in convo).lower()


def is_ifeval_like(convo: List[Dict[str, str]]) -> bool:
    text = joined_text(convo)
    return any(k in text for k in IFEVAL_KEYWORDS)


def is_python_code_like(convo: List[Dict[str, str]]) -> bool:
    text = joined_text(convo)
    if "python" not in text and "def " not in text:
        return False
    return any(k in text for k in CODE_KEYWORDS)


def collect_conversations(
    dataset_name: str,
    split: str,
    target_size: int,
    converter,
    predicate=None,
    dataset_config: Optional[str] = None,
    seed: int = 0,
    streaming: bool = True,
    max_scan: int = 500_000,
) -> List[List[Dict[str, str]]]:
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=streaming)
    rng = random.Random(seed)
    rows = list(ds.take(max_scan)) if streaming else list(ds)
    rng.shuffle(rows)

    out = []
    for record in rows:
        convo = converter(record)
        if not convo:
            continue
        if predicate and not predicate(convo):
            continue
        out.append(convo)
        if len(out) >= target_size:
            break

    if len(out) < target_size:
        raise RuntimeError(
            f"Only collected {len(out)} examples from {dataset_name}; target was {target_size}. "
            f"Increase --max_scan or relax filtering."
        )
    return out


def to_data(conversations, renderer, max_length: int):
    data = []
    skipped = 0
    for convo in conversations:
        try:
            datum = conversation_to_datum(
                convo,
                renderer,
                max_length=max_length,
                train_on_what=renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES,
            )
            data.append(datum)
        except Exception:
            skipped += 1
    if not data:
        raise RuntimeError("No usable training examples after rendering.")
    return data, skipped


def make_batch(task_data, batch_size: int, weights: Dict[str, float], rng: random.Random):
    tasks = list(weights.keys())
    probs = np.array([weights[t] for t in tasks], dtype=float)
    probs = probs / probs.sum()

    batch = []
    counts = {t: 0 for t in tasks}
    chosen_tasks = rng.choices(tasks, weights=probs.tolist(), k=batch_size)
    for task in chosen_tasks:
        item = rng.choice(task_data[task])
        batch.append(item)
        counts[task] += 1
    return batch, counts


def current_lr(step: int, base_lr: float, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return base_lr
    if step >= warmup_steps:
        return base_lr
    return base_lr * float(step + 1) / float(warmup_steps)


def save_checkpoint(sc, tc, name: str, publish: bool):
    ckpt = tc.save_weights_for_sampler(name=name).result()
    checkpoint_path = ckpt.path
    if publish:
        rest_client = sc.create_rest_client()
        rest_client.publish_checkpoint_from_tinker_path(checkpoint_path).result()
    return checkpoint_path


def parse_save_steps(raw: str, num_steps: int) -> List[int]:
    if raw.strip().lower() == "default":
        steps = [50, 100] + list(range(200, num_steps + 1, 100))
        if num_steps not in steps:
            steps.append(num_steps)
        return sorted(set(s for s in steps if 1 <= s <= num_steps))
    return sorted(set(int(x.strip()) for x in raw.split(",") if x.strip()))


def main():
    parser = argparse.ArgumentParser(description="Train a multi-task LoRA checkpoint")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--num_steps", type=int, default=800)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup_steps", type=int, default=50)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--checkpoint_name", type=str, default="mtl_3b_gsm45_tulu35_code20")
    parser.add_argument("--save_steps", type=str, default="default")
    parser.add_argument("--no_publish", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gsm_size", type=int, default=7473)
    parser.add_argument("--tulu_size", type=int, default=12000)
    parser.add_argument("--code_size", type=int, default=4000)
    parser.add_argument("--gsm_weight", type=float, default=0.45)
    parser.add_argument("--tulu_weight", type=float, default=0.35)
    parser.add_argument("--code_weight", type=float, default=0.20)
    parser.add_argument("--max_scan", type=int, default=500000)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    save_steps = parse_save_steps(args.save_steps, args.num_steps)

    print(f"Model: {args.model}")
    print(f"Save steps: {save_steps}")

    tokenizer = get_tokenizer(args.model)
    renderer_name = model_info.get_recommended_renderer_name(args.model)
    renderer = renderers.get_renderer(renderer_name, tokenizer)
    print(f"Renderer: {renderer_name}")

    print("Loading GSM8K...")
    gsm_convos = collect_conversations(
        "openai/gsm8k", "train", args.gsm_size, gsm8k_conversation,
        dataset_config="main", seed=args.seed, streaming=False, max_scan=args.max_scan,
    )

    print("Loading filtered Tulu...")
    tulu_convos = collect_conversations(
        "allenai/tulu-3-sft-mixture", "train", args.tulu_size, generic_conversation,
        predicate=is_ifeval_like, seed=args.seed + 1, streaming=True, max_scan=args.max_scan,
    )

    print("Loading filtered code data...")
    code_convos = collect_conversations(
        "nvidia/OpenCodeInstruct", "train", args.code_size, generic_conversation,
        predicate=is_python_code_like, seed=args.seed + 2, streaming=True, max_scan=args.max_scan,
    )

    print("Rendering data...")
    gsm_data, gsm_skipped = to_data(gsm_convos, renderer, args.max_length)
    tulu_data, tulu_skipped = to_data(tulu_convos, renderer, args.max_length)
    code_data, code_skipped = to_data(code_convos, renderer, args.max_length)

    task_data = {"gsm": gsm_data, "tulu": tulu_data, "code": code_data}
    task_weights = {"gsm": args.gsm_weight, "tulu": args.tulu_weight, "code": args.code_weight}

    print(f"Usable examples: gsm={len(gsm_data)}, tulu={len(tulu_data)}, code={len(code_data)}")
    print(f"Skipped examples: gsm={gsm_skipped}, tulu={tulu_skipped}, code={code_skipped}")
    print(f"Sampling weights: {task_weights}")

    sc = tinker.ServiceClient()
    tc = sc.create_lora_training_client(base_model=args.model, rank=args.rank)

    checkpoint_records = []
    publish = not args.no_publish

    print(f"Training for {args.num_steps} steps")
    for step in range(args.num_steps):
        lr = current_lr(step, args.lr, args.warmup_steps)
        adam_params = types.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
        batch, counts = make_batch(task_data, args.batch_size, task_weights, rng)

        fwd_bwd_future = tc.forward_backward(batch, loss_fn="cross_entropy")
        optim_future = tc.optim_step(adam_params)
        fwd_bwd_result = fwd_bwd_future.result()
        optim_future.result()

        logprobs = np.concatenate([o["logprobs"].tolist() for o in fwd_bwd_result.loss_fn_outputs])
        weights = np.concatenate([d.loss_fn_inputs["weights"].tolist() for d in batch])
        loss = -np.dot(logprobs, weights) / max(weights.sum(), 1)

        step_num = step + 1
        if step_num % 10 == 0 or step_num in save_steps:
            print(
                f"Step {step_num}/{args.num_steps} | loss={loss:.4f} | lr={lr:.2e} | "
                f"gsm={counts['gsm']} tulu={counts['tulu']} code={counts['code']}"
            )

        if step_num in save_steps:
            ckpt_name = f"{args.checkpoint_name}_step{step_num}"
            print(f"Saving checkpoint: {ckpt_name}")
            path = save_checkpoint(sc, tc, ckpt_name, publish=publish)
            checkpoint_records.append({"step": step_num, "name": ckpt_name, "path": path, "published": publish})
            print(f"Checkpoint saved: {path}")

    info = {
        "base_model": args.model,
        "renderer_name": renderer_name,
        "training": {
            "num_steps": args.num_steps,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "warmup_steps": args.warmup_steps,
            "lora_rank": args.rank,
            "max_length": args.max_length,
            "seed": args.seed,
            "sampling_weights": task_weights,
            "dataset_sizes": {
                "gsm": len(gsm_data),
                "tulu": len(tulu_data),
                "code": len(code_data),
            },
        },
        "checkpoints": checkpoint_records,
    }

    info_path = os.path.join(EVAL_DIR, f"checkpoint_info_{args.checkpoint_name}.json")
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)

    print(f"Checkpoint info saved to {info_path}")
    if checkpoint_records:
        print("Evaluate checkpoints with:")
        for record in checkpoint_records:
            print(
                f"python evaluation/eval_all.py --checkpoint_path \"{record['path']}\" "
                f"--base_model {args.model} --limit 50"
            )


if __name__ == "__main__":
    main()
