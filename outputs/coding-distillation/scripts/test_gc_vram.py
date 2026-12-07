import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from datasets import Dataset

print("Testing 2-step training on Qwen/Qwen3.5-4B with gradient checkpointing...")
model_id = "Qwen/Qwen3.5-4B"
tok = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    attn_implementation="sdpa"
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.enable_input_require_grads()

sample_ids = [100] * 512
sample_labels = [-100] * 200 + [100] * 312
dataset = Dataset.from_dict({
    "input_ids": [sample_ids, sample_ids],
    "attention_mask": [[1]*512, [1]*512],
    "labels": [sample_labels, sample_labels]
})

training_args = TrainingArguments(
    output_dir="/tmp/smoke_qwen35_gc",
    max_steps=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-4,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
t0 = time.time()
res = trainer.train()
elapsed = time.time() - t0
print(f"2 steps completed in {elapsed:.2f}s! Loss: {res.training_loss:.4f}")
print("Peak VRAM with Gradient Checkpointing:", round(torch.cuda.max_memory_allocated() / 1024**3, 2), "GB")
