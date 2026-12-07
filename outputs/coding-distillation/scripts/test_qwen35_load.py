import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

print("Testing Qwen3.5-4B loading in WSL2...")
t0 = time.time()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
print(f"Tokenizer loaded in {round(time.time() - t0, 2)}s")

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-4B",
    torch_dtype=torch.bfloat16,
    device_map="cuda:0",
    attn_implementation="sdpa"
)
print(f"Model loaded in {round(time.time() - t0, 2)}s")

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
print("PyTorch VRAM allocated:", round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")
print("PyTorch VRAM reserved:", round(torch.cuda.memory_reserved() / 1024**3, 2), "GB")
