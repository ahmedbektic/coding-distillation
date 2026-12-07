import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model, PeftModel
from pathlib import Path

print("Testing adapter save and merge_and_unload on Falcon3-1B...")
model_id = "tiiuae/Falcon3-1B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="cuda:0"
)

lora_config = LoraConfig(
    r=16,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM"
)
peft_model = get_peft_model(model, lora_config)

test_adapter_dir = Path("/tmp/test_adapter_falcon")
peft_model.save_pretrained(str(test_adapter_dir))
tok.save_pretrained(str(test_adapter_dir))
print("Adapter saved to", test_adapter_dir)

# Free GPU memory
del peft_model
del model
torch.cuda.empty_cache()

# Load base model on CPU and merge
print("Loading base model on CPU to merge...")
t0 = time.time()
base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(base, str(test_adapter_dir)).merge_and_unload()
test_merged_dir = Path("/tmp/test_merged_falcon")
merged.save_pretrained(str(test_merged_dir))
tok.save_pretrained(str(test_merged_dir))
print(f"Merged model saved in {round(time.time() - t0, 2)}s to {test_merged_dir}")
