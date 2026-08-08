#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import inspect
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

IGNORE_INDEX = -100


def parse_args():
    parser = argparse.ArgumentParser(
        description="Multi-dataset SFT + LoRA fine-tuning for Qwen3 recipe-to-CiboLingua."
    )

    parser.add_argument("--model_name", default="Qwen/Qwen3-0.6B")

    # Preferred: pass multiple files after --train_files.
    parser.add_argument("--train_files", nargs="+", default=None)
    # Backward-compatible single-file option.
    parser.add_argument("--train_file", default=None)

    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_seq_length", type=int, default=4096)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=8e-5)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)

    parser.add_argument("--validation_split", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--logging_steps", type=int, default=5)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_total_limit", type=int, default=3)

    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--use_cpu", action="store_true")

    args = parser.parse_args()

    files = []
    if args.train_files:
        files.extend(args.train_files)
    if args.train_file:
        files.append(args.train_file)

    if not files:
        parser.error("Provide --train_files FILE1 FILE2 ... or --train_file FILE.")

    args.train_files = files
    return args


def validate_record(obj: Dict, source: str, line_id: int) -> None:
    if "messages" not in obj:
        raise ValueError(f"{source}, line {line_id}: missing 'messages'.")

    messages = obj["messages"]
    if len(messages) != 3:
        raise ValueError(
            f"{source}, line {line_id}: expected exactly 3 messages."
        )

    expected_roles = ["system", "user", "assistant"]
    roles = [m.get("role") for m in messages]
    if roles != expected_roles:
        raise ValueError(
            f"{source}, line {line_id}: roles must be {expected_roles}, got {roles}."
        )

    for index, message in enumerate(messages):
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(
                f"{source}, line {line_id}: empty content in message {index}."
            )


def load_jsonl_files(paths: Sequence[str]) -> List[Dict]:
    records: List[Dict] = []
    seen_recipe_ids = set()

    for path_string in paths:
        path = Path(path_string)
        if not path.is_file():
            raise FileNotFoundError(f"Training file not found: {path}")

        file_count = 0
        with path.open("r", encoding="utf-8") as handle:
            for line_id, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}, line {line_id}: invalid JSON: {exc}"
                    ) from exc

                validate_record(obj, str(path), line_id)

                recipe_id = obj.get("recipe_id")
                if recipe_id:
                    if recipe_id in seen_recipe_ids:
                        raise ValueError(
                            f"Duplicate recipe_id across datasets: {recipe_id}"
                        )
                    seen_recipe_ids.add(recipe_id)

                obj["_source_file"] = path.name
                records.append(obj)
                file_count += 1

        print(f"Loaded {file_count} samples from {path}", flush=True)

    if not records:
        raise ValueError("No training samples were loaded.")

    print(f"Combined training samples: {len(records)}", flush=True)
    return records


def apply_qwen_chat_template(tokenizer, messages: List[Dict], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def build_sft_example(tokenizer, record: Dict, max_seq_length: int) -> Dict:
    messages = record["messages"]
    prompt_messages = messages[:2]

    prompt_text = apply_qwen_chat_template(
        tokenizer, prompt_messages, add_generation_prompt=True
    )
    full_text = apply_qwen_chat_template(
        tokenizer, messages, add_generation_prompt=False
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=max_seq_length,
    )["input_ids"]

    prompt_len = min(len(prompt_ids), len(full_ids))
    labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]

    supervised_tokens = sum(token != IGNORE_INDEX for token in labels)
    if supervised_tokens == 0:
        raise ValueError(
            f"Sample {record.get('recipe_id', '<unknown>')} has no supervised "
            "assistant tokens after truncation. Increase --max_seq_length."
        )

    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
        "recipe_id": record.get("recipe_id", ""),
        "source_file": record.get("_source_file", ""),
    }


def build_datasets(tokenizer, records: List[Dict], args):
    rng = random.Random(args.seed)
    rng.shuffle(records)

    examples = [
        build_sft_example(tokenizer, record, args.max_seq_length)
        for record in records
    ]

    lengths = [len(x["input_ids"]) for x in examples]
    supervised_lengths = [
        sum(token != IGNORE_INDEX for token in x["labels"])
        for x in examples
    ]
    truncated_count = sum(length == args.max_seq_length for length in lengths)

    print(f"Min sequence length: {min(lengths)}", flush=True)
    print(f"Max sequence length: {max(lengths)}", flush=True)
    print(f"Average sequence length: {sum(lengths) / len(lengths):.2f}", flush=True)
    print(f"Average supervised output length: "
          f"{sum(supervised_lengths) / len(supervised_lengths):.2f}", flush=True)
    print(f"Samples at max length: {truncated_count}/{len(examples)}", flush=True)

    validation_size = 0
    if args.validation_split > 0:
        validation_size = max(1, round(len(examples) * args.validation_split))
        if validation_size >= len(examples):
            raise ValueError("--validation_split leaves no training samples.")

    eval_examples = examples[:validation_size]
    train_examples = examples[validation_size:]

    # Trainer only needs tensorizable fields.
    tensor_fields = {"input_ids", "attention_mask", "labels"}
    train_dataset = Dataset.from_list([
        {k: value for k, value in item.items() if k in tensor_fields}
        for item in train_examples
    ])
    eval_dataset = None
    if eval_examples:
        eval_dataset = Dataset.from_list([
            {k: value for k, value in item.items() if k in tensor_fields}
            for item in eval_examples
        ])

    print(f"Train samples: {len(train_dataset)}", flush=True)
    print(f"Validation samples: {len(eval_dataset) if eval_dataset else 0}", flush=True)
    return train_dataset, eval_dataset


class SFTDataCollator:
    def __init__(self, tokenizer):
        self.pad_token_id = tokenizer.pad_token_id

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        max_length = max(len(item["input_ids"]) for item in features)

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []

        for item in features:
            padding = max_length - len(item["input_ids"])
            batch_input_ids.append(
                item["input_ids"] + [self.pad_token_id] * padding
            )
            batch_attention_mask.append(
                item["attention_mask"] + [0] * padding
            )
            batch_labels.append(
                item["labels"] + [IGNORE_INDEX] * padding
            )

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def add_supported_argument(target: Dict, signature, names, value):
    for name in names:
        if name in signature.parameters:
            target[name] = value
            return


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    cpu_threads = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 8))
    torch.set_num_threads(cpu_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Fine-tuning method: SFT + LoRA", flush=True)
    print("Base model:", args.model_name, flush=True)
    print("Training files:", args.train_files, flush=True)
    print("CPU threads:", cpu_threads, flush=True)
    print("CUDA available:", torch.cuda.is_available(), flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    records = load_jsonl_files(args.train_files)
    train_dataset, eval_dataset = build_datasets(tokenizer, records, args)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=torch.float32,
        trust_remote_code=True,
        device_map=None,
        low_cpu_mem_usage=True,
    )
    model.config.use_cache = False

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_signature = inspect.signature(TrainingArguments.__init__)
    training_kwargs = {
        "output_dir": str(output_dir),
        "use_cpu": args.use_cpu,
        "fp16": False,
        "bf16": False,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_ratio": 0.05,
        "weight_decay": 0.01,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "dataloader_num_workers": args.dataloader_num_workers,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": args.seed,
        "data_seed": args.seed,
        "optim": "adamw_torch",
    }

    if eval_dataset is not None:
        add_supported_argument(
            training_kwargs,
            training_signature,
            ["eval_strategy", "evaluation_strategy"],
            "steps",
        )
        training_kwargs["eval_steps"] = args.eval_steps
    else:
        add_supported_argument(
            training_kwargs,
            training_signature,
            ["eval_strategy", "evaluation_strategy"],
            "no",
        )

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": SFTDataCollator(tokenizer),
    }

    trainer_signature = inspect.signature(Trainer.__init__)
    if "processing_class" in trainer_signature.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_signature.parameters:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainer.save_state()

    print("Fine-tuning finished.", flush=True)
    print("LoRA adapter saved to:", output_dir, flush=True)


if __name__ == "__main__":
    main()
