import torch

print("Testing Unsloth and HF model loading...")
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

models = [
    "Qwen/Qwen3.5-4B",
    "tiiuae/Falcon3-3B-Instruct",
    "Qwen/Qwen3-1.7B",
    "tiiuae/Falcon3-1B-Instruct"
]

for m in models:
    print(f"\n==================== Checking {m} ====================")
    # Test Unsloth FastLanguageModel
    try:
        from unsloth import FastLanguageModel
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=m,
            max_seq_length=2048,
            load_in_4bit=False,
            device_map="cuda:0"
        )
        print(f"Unsloth FastLanguageModel supported for {m}!")
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        print(f"Unsloth direct failed ({e}), checking standard Transformers + PEFT...")
        try:
            tokenizer = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
            model = AutoModelForCausalLM.from_pretrained(
                m,
                torch_dtype=torch.bfloat16,
                device_map="cuda:0",
                trust_remote_code=True
            )
            lora_config = LoraConfig(
                r=16,
                lora_alpha=16,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"] if "Qwen" in m else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "dense", "dense_h_to_4h", "dense_4h_to_h"],
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM"
            )
            model = get_peft_model(model, lora_config)
            print(f"Transformers + PEFT LoRA works for {m}!")
            del model
            torch.cuda.empty_cache()
        except Exception as e2:
            print(f"Standard HF failed: {e2}")
