import json
from transformers import AutoTokenizer

students = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "falcon3_3b": "tiiuae/Falcon3-3B-Instruct",
    "qwen3_1.7b": "Qwen/Qwen3-1.7B",
    "falcon3_1b": "tiiuae/Falcon3-1B-Instruct",
}

sample = {
    "system": "You are an expert algorithm tutor and competitive programmer.",
    "prompt": "Write a python function to compute factorial of n.\nSignature: def factorial(n: int) -> int:",
    "completion": "### Algorithm Explanation\nWe use recursion.\n\n### Python 3 Solution\n```python\ndef factorial(n: int) -> int:\n    return 1 if n <= 1 else n * factorial(n - 1)\n```"
}

for name, model_id in students.items():
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt_msgs = [
        {"role": "system", "content": sample["system"]},
        {"role": "user", "content": sample["prompt"]}
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": sample["completion"]}]
    
    # Handle thinking mode kwargs if supported
    extra_kw = {"enable_thinking": False} if "Qwen3.5" in model_id else {}
    
    prompt_text = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False, **extra_kw)
    full_text = tok.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=False, **extra_kw)
    
    starts = full_text.startswith(prompt_text)
    prompt_tokens = tok(prompt_text, add_special_tokens=False)["input_ids"]
    full_tokens = tok(full_text, add_special_tokens=False)["input_ids"]
    
    print(f"[{name}] Prefix match: {starts} | Prompt tokens: {len(prompt_tokens)} | Full tokens: {len(full_tokens)}")
    if not starts:
        print(f"  Prompt tail: {repr(prompt_text[-40:])}")
        print(f"  Full cut:    {repr(full_text[:len(prompt_text)+10])}")
