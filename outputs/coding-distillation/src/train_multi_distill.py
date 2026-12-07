"""
Universal BF16 LoRA knowledge distillation trainer supporting all 4 student models
(Qwen3.5-4B, Falcon3-3B, Qwen3-1.7B, Falcon3-1B) across all 6 teacher consensus datasets.

Guarantees:
- Response-only loss masking (-100 on prompt/system tokens).
- Zero silent truncation assertion against max_seq_length.
- Full BF16 LoRA training with gradient checkpointing for VRAM safety.
- Detailed training report JSON logging metrics, loss, and duration.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)


STUDENT_MODEL_MAP = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "falcon3_3b": "tiiuae/Falcon3-3B-Instruct",
    "qwen3_1.7b": "Qwen/Qwen3-1.7B",
    "falcon3_1b": "tiiuae/Falcon3-1B-Instruct",
}

TEACHER_LIST = [
    "qwen25",
    "qwencoder",
    "deepseek",
    "codegemma",
    "mistral",
    "codellama",
]

TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class MetricsCallback(TrainerCallback):
    def __init__(self) -> None:
        self.step_losses: List[Dict[str, Any]] = []

    def on_log(self, args: Any, state: Any, control: Any, logs: Optional[Dict[str, Any]] = None, **kwargs: Any) -> None:
        if logs and "loss" in logs:
            self.step_losses.append({
                "step": state.global_step,
                "epoch": round(state.epoch or 0.0, 3),
                "loss": float(logs["loss"]),
                "learning_rate": float(logs.get("learning_rate", 0.0)),
            })


def load_and_format_dataset(
    data_path: Path,
    tokenizer: Any,
    model_id: str,
    max_seq_length: int = 2048,
) -> tuple[Dataset, Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No records found in dataset: {data_path}")

    extra_kw = {"enable_thinking": False} if "Qwen3.5" in model_id else {}
    
    input_ids_list: List[List[int]] = []
    attention_mask_list: List[List[int]] = []
    labels_list: List[List[int]] = []
    token_lengths: List[int] = []

    for r in rows:
        prompt_msgs = [
            {"role": "system", "content": r["system"]},
            {"role": "user", "content": r["prompt"]},
        ]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": r["completion"]}]

        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs, add_generation_prompt=True, tokenize=False, **extra_kw
        )
        full_text = tokenizer.apply_chat_template(
            full_msgs, add_generation_prompt=False, tokenize=False, **extra_kw
        )

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

        if len(full_ids) > max_seq_length:
            raise ValueError(
                f"Problem {r.get('problem_id')} sequence length {len(full_ids)} "
                f"exceeds max_seq_length {max_seq_length}!"
            )

        labels = list(full_ids)
        # Mask out system + user prompt tokens so loss is only computed on assistant response
        prompt_len = min(len(prompt_ids), len(full_ids))
        for i in range(prompt_len):
            labels[i] = -100

        input_ids_list.append(full_ids)
        attention_mask_list.append([1] * len(full_ids))
        labels_list.append(labels)
        token_lengths.append(len(full_ids))

    dataset = Dataset.from_dict({
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list,
    })

    stats = {
        "num_records": len(rows),
        "min_tokens": min(token_lengths),
        "max_tokens": max(token_lengths),
        "avg_tokens": round(sum(token_lengths) / len(token_lengths), 1),
    }
    return dataset, stats


def train(
    teacher: str,
    student: str,
    data_path: Path,
    output_dir: Path,
    epochs: int = 2,
    batch_size: int = 1,
    grad_accum: int = 8,
    lr: float = 1e-4,
    max_seq_length: int = 2048,
    lora_r: int = 16,
    lora_alpha: int = 16,
    smoke_steps: int = 0,
) -> Path:
    start_time = time.perf_counter()
    model_id = STUDENT_MODEL_MAP[student]

    print(f"\n=======================================================", flush=True)
    print(f"Distilling {teacher.upper()} -> {student.upper()} ({model_id})", flush=True)
    print(f"Data: {data_path}", flush=True)
    print(f"Output: {output_dir}", flush=True)
    print(f"=======================================================\n", flush=True)

    # 1. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. Dataset & Masking
    dataset, data_stats = load_and_format_dataset(data_path, tokenizer, model_id, max_seq_length)
    print(f"[DATA] Loaded {data_stats['num_records']} records. "
          f"Tokens: min={data_stats['min_tokens']}, max={data_stats['max_tokens']}, avg={data_stats['avg_tokens']}", flush=True)

    # 3. Model
    print(f"[MODEL] Loading {model_id} in BF16 on GPU...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    peft_model.enable_input_require_grads()
    peft_model.print_trainable_parameters()

    # 4. Training Arguments
    output_dir.mkdir(parents=True, exist_ok=True)
    max_steps = smoke_steps if smoke_steps > 0 else -1

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs if max_steps < 0 else 1,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1 if smoke_steps > 0 else 5,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    metrics_cb = MetricsCallback()

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        callbacks=[metrics_cb],
    )

    # 5. Train
    print("[TRAIN] Starting training...", flush=True)
    t_train_start = time.perf_counter()
    train_res = trainer.train()
    train_duration = round(time.perf_counter() - t_train_start, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1024**3, 2)

    print(f"[TRAIN] Finished in {train_duration}s. Final loss: {train_res.training_loss:.4f}, Peak VRAM: {peak_vram_gb} GB", flush=True)

    # 6. Save Adapter
    adapter_save_dir = output_dir
    print(f"[SAVE] Saving adapter to {adapter_save_dir}...", flush=True)
    peft_model.save_pretrained(str(adapter_save_dir))
    tokenizer.save_pretrained(str(adapter_save_dir))

    total_duration = round(time.perf_counter() - start_time, 2)
    report = {
        "teacher": teacher,
        "student": student,
        "model_id": model_id,
        "data_path": str(data_path),
        "data_stats": data_stats,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": lr,
        "max_seq_length": max_seq_length,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "smoke_steps": smoke_steps,
        "training_steps": train_res.global_step,
        "final_loss": round(float(train_res.training_loss), 4),
        "train_duration_seconds": train_duration,
        "total_duration_seconds": total_duration,
        "peak_vram_gb": peak_vram_gb,
        "step_losses": metrics_cb.step_losses,
        "status": "COMPLETED",
    }

    report_path = output_dir / "training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[REPORT] Saved training report to {report_path}\n", flush=True)

    # Clean up GPU
    del peft_model
    del model
    del trainer
    torch.cuda.empty_cache()

    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal BF16 LoRA knowledge distillation trainer.")
    parser.add_argument("--teacher", required=True, choices=TEACHER_LIST, help="Teacher model name")
    parser.add_argument("--student", required=True, choices=list(STUDENT_MODEL_MAP.keys()), help="Student model name")
    parser.add_argument("--data-path", type=Path, default=None, help="Path to SFT JSONL dataset")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save adapter")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--smoke-steps", type=int, default=0)

    args = parser.parse_args()

    default_data_dir = Path("data-v3/distillation/unanimous_270")
    if not default_data_dir.exists():
        default_data_dir = Path("outputs/coding-distillation/data-v3/distillation/unanimous_270")

    if args.data_path is None:
        data_path = default_data_dir / f"{args.teacher}_consensus270_sft.jsonl"
    else:
        data_path = args.data_path

    if args.output_dir is None:
        output_dir = Path(f"results-v3/distillation/{args.teacher}_{args.student}/adapter")
    else:
        output_dir = args.output_dir

    train(
        teacher=args.teacher,
        student=args.student,
        data_path=data_path,
        output_dir=output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        max_seq_length=args.max_seq_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        smoke_steps=args.smoke_steps,
    )


if __name__ == "__main__":
    main()
