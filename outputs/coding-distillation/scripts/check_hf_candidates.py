from huggingface_hub import HfApi

api = HfApi()
candidates = [
    "Qwen/Qwen3.5-4B",
    "tiiuae/Falcon3-3B-Instruct",
    "tiiuae/Falcon3-1B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct"
]
for c in candidates:
    try:
        info = api.model_info(c)
        print(f"{c}: FOUND")
    except Exception as e:
        print(f"{c}: NOT FOUND ({e})")
