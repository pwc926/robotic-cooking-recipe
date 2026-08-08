#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = (
    "Convert the given DNA-style recipe input into a valid CiboLingua execution plan. "
    "Output only the CIBOLINGUA_EXECUTION_PLAN block. "
    "Do not output explanations, markdown, or extra text."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Formal Qwen3 + LoRA inference for CiboLingua."
    )
    parser.add_argument("--base_model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--output_file", required=True)

    parser.add_argument("--max_input_length", type=int, default=4096)
    parser.add_argument("--max_new_tokens", type=int, default=2304)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--num_threads", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start_index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_input", action="store_true")
    parser.add_argument("--merge_lora", action="store_true")
    parser.add_argument("--use_cpu", action="store_true")
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[Tuple[int, Dict]]:
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                yield index, json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {index + 1} in {path}: {exc}"
                ) from exc


def count_jsonl(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        return sum(bool(line.strip()) for line in handle)


def extract_messages(record: Dict):
    if "messages" not in record:
        raise ValueError("Test record is missing 'messages'.")

    system_content = DEFAULT_SYSTEM_PROMPT
    user_content = None
    reference = ""

    for message in record["messages"]:
        role = message.get("role")
        content = message.get("content", "")
        if role == "system" and content.strip():
            system_content = content
        elif role == "user":
            user_content = content
        elif role == "assistant":
            reference = content

    if not user_content:
        raise ValueError("Test record has no user input.")

    prompt_messages = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]
    return prompt_messages, user_content, reference


def apply_chat_template(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def clean_prediction(text: str) -> str:
    text = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    return text.strip()


def count_operations(user_text: str) -> int:
    return len(re.findall(r"\[OPERATION\]", user_text))


def extract_ep_actions(output: str):
    match = re.search(r"EP\s*=\s*<([^>]*)>", output)
    if not match:
        return []
    return [value.strip() for value in match.group(1).split(",") if value.strip()]


def extract_action_blocks(output: str):
    return sorted({
        int(match)
        for match in re.findall(r"(?:^|\n)\s*A_(\d+)\s*\{", output)
    })


def evaluate_structure(prediction: str, expected_actions: int, reference: str) -> Dict:
    required_top_level = [
        "PLAN_ID =",
        "RECIPE_ID =",
        "LANGUAGE =",
        "INGREDIENTS = {",
        "RESOURCES = {",
        "TOOL = {",
        "CONTAINER = {",
        "EP = <",
    ]

    ep_actions = extract_ep_actions(prediction)
    action_blocks = extract_action_blocks(prediction)
    expected_ep = [f"A_{index}" for index in range(1, expected_actions + 1)]
    expected_blocks = list(range(1, expected_actions + 1))

    starts_with_plan = prediction.startswith("CIBOLINGUA_EXECUTION_PLAN")
    brace_balance = (
        prediction.count("{") == prediction.count("}")
        and prediction.count("{") > 0
    )
    field_rate = sum(field in prediction for field in required_top_level) / len(required_top_level)
    ep_order_match = ep_actions == expected_ep
    action_count_match = action_blocks == expected_blocks
    normalized_exact_match = None
    if reference:
        normalize = lambda value: re.sub(r"\s+", "", value.strip())
        normalized_exact_match = normalize(prediction) == normalize(reference)

    return {
        "starts_with_plan": starts_with_plan,
        "brace_balance": brace_balance,
        "top_level_required_field_rate": field_rate,
        "expected_action_count": expected_actions,
        "ep_action_count": len(ep_actions),
        "action_block_count": len(action_blocks),
        "ep_order_match": ep_order_match,
        "action_count_match": action_count_match,
        "normalized_exact_match": normalized_exact_match,
        "structure_pass": (
            starts_with_plan
            and brace_balance
            and field_rate == 1.0
            and ep_order_match
            and action_count_match
        ),
    }


def load_completed_indices(output_file: Path) -> Set[int]:
    completed: Set[int] = set()
    if not output_file.exists():
        return completed

    with output_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                item = json.loads(line)
            except Exception:
                continue
            if "index" in item and "prediction" in item and "error" not in item:
                completed.add(int(item["index"]))
    return completed


def validate_paths(test_file: Path, adapter_dir: Path):
    if not test_file.is_file():
        raise FileNotFoundError(f"Test file not found: {test_file}")
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory not found: {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_dir}")
    if not (
        (adapter_dir / "adapter_model.safetensors").is_file()
        or (adapter_dir / "adapter_model.bin").is_file()
    ):
        raise FileNotFoundError(f"Missing adapter weights in {adapter_dir}")


def main():
    args = parse_args()

    test_file = Path(args.test_file)
    adapter_dir = Path(args.adapter_dir)
    output_file = Path(args.output_file)
    summary_file = output_file.with_suffix(output_file.suffix + ".summary.json")

    validate_paths(test_file, adapter_dir)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    threads = args.num_threads or int(
        os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8)
    )
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    device = torch.device(
        "cpu" if args.use_cpu or not torch.cuda.is_available() else "cuda"
    )
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16

    print("Base model:", args.base_model, flush=True)
    print("Adapter:", adapter_dir, flush=True)
    print("Test file:", test_file, flush=True)
    print("Device:", device, flush=True)
    print("CPU threads:", threads, flush=True)

    tokenizer_path = adapter_dir
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=dtype,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)

    if args.merge_lora:
        model = model.merge_and_unload()

    model.to(device)
    model.eval()

    total_samples = count_jsonl(test_file)
    completed = load_completed_indices(output_file) if args.resume else set()
    write_mode = "a" if args.resume and output_file.exists() else "w"

    generated_count = 0
    skipped_count = 0
    error_count = 0
    structure_pass_count = 0
    exact_match_count = 0
    reference_count = 0
    total_generation_seconds = 0.0

    with output_file.open(write_mode, encoding="utf-8") as output_handle:
        for index, record in iter_jsonl(test_file):
            if index < args.start_index or index in completed:
                skipped_count += 1
                continue
            if args.limit and generated_count >= args.limit:
                break

            sample_start = time.time()

            try:
                messages, user_input, reference = extract_messages(record)
                prompt = apply_chat_template(tokenizer, messages)

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=args.max_input_length,
                )
                inputs = {key: value.to(device) for key, value in inputs.items()}

                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        repetition_penalty=args.repetition_penalty,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )

                prompt_tokens = inputs["input_ids"].shape[-1]
                generated_tokens = generated[0][prompt_tokens:]
                prediction = clean_prediction(
                    tokenizer.decode(generated_tokens, skip_special_tokens=True)
                )

                expected_actions = count_operations(user_input)
                metrics = evaluate_structure(
                    prediction, expected_actions, reference
                )

                duration = time.time() - sample_start
                total_generation_seconds += duration

                if metrics["structure_pass"]:
                    structure_pass_count += 1
                if reference:
                    reference_count += 1
                    if metrics["normalized_exact_match"]:
                        exact_match_count += 1

                result = {
                    "index": index,
                    "recipe_id": record.get("recipe_id", f"sample_{index}"),
                    "prediction": prediction,
                    "reference": reference,
                    "metrics": metrics,
                    "input_token_length": int(prompt_tokens),
                    "output_token_length": int(generated_tokens.shape[0]),
                    "generation_seconds": round(duration, 3),
                }
                if args.save_input:
                    result["input"] = user_input

                output_handle.write(
                    json.dumps(result, ensure_ascii=False) + "\n"
                )
                output_handle.flush()
                generated_count += 1

                print(
                    f"[{index + 1}/{total_samples}] "
                    f"structure_pass={metrics['structure_pass']} "
                    f"seconds={duration:.2f}",
                    flush=True,
                )

            except Exception as exc:
                error_count += 1
                output_handle.write(json.dumps({
                    "index": index,
                    "recipe_id": record.get("recipe_id", f"sample_{index}"),
                    "error": repr(exc),
                }, ensure_ascii=False) + "\n")
                output_handle.flush()
                print(f"[{index + 1}/{total_samples}] ERROR: {exc!r}", flush=True)

    summary = {
        "base_model": args.base_model,
        "adapter_dir": str(adapter_dir),
        "test_file": str(test_file),
        "output_file": str(output_file),
        "total_samples_in_file": total_samples,
        "generated_samples": generated_count,
        "skipped_samples": skipped_count,
        "error_samples": error_count,
        "structure_pass_count": structure_pass_count,
        "structure_pass_rate": (
            structure_pass_count / generated_count if generated_count else 0.0
        ),
        "reference_samples": reference_count,
        "normalized_exact_match_count": exact_match_count,
        "normalized_exact_match_rate": (
            exact_match_count / reference_count if reference_count else None
        ),
        "total_generation_seconds": round(total_generation_seconds, 3),
        "average_generation_seconds": (
            round(total_generation_seconds / generated_count, 3)
            if generated_count else None
        ),
        "cpu_threads": threads,
    }

    summary_file.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("Inference finished.", flush=True)
    print("Predictions:", output_file, flush=True)
    print("Summary:", summary_file, flush=True)


if __name__ == "__main__":
    main()
