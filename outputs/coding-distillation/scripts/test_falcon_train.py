import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
from datasets import Dataset

print("Testing Hugging Face PEFT LoRA training on Falcon3-1B...")
model_id = "tiiuae/Falcon3-1B-Instruct"

tok = AutoTokenizer.from_pretrained(model_id)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
)

# Target linear layers
lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

sample_text = "<|system|>\nYou are an algorithm tutor.\n<|user|>\nAdd two numbers.\n<|assistant|>\ndef add(a, b):\n    return a + b<|endoftext|>"
enc = tok([sample_text, sample_text], return_tensors="pt", padding=True, truncation=True, max_length=128)
dataset = Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": enc["input_ids"]})

training_args = TrainingArguments(
    output_dir="/tmp/smoke_falcon",
    max_steps=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    learning_rate=1e-4,
    bf16=True,
    logging_steps=1,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

print("Starting 2-step smoke training...")
res = trainer.train()
print("Training succeeded! Loss:", res.training_loss)
