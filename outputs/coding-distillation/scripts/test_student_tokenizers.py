import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

models_to_test = [
    "Qwen/Qwen3.5-4B",
    "tiiuae/Falcon3-3B-Instruct",
    "Qwen/Qwen3-1.7B",
    "tiiuae/Falcon3-1B-Instruct"
]

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))

for m in models_to_test:
    print(f"\n--- Testing tokenizer & config for {m} ---")
    try:
        tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
        print(f"Tokenizer loaded! Vocab size: {len(tok)}")
    except Exception as e:
        print(f"Tokenizer failed: {e}")
