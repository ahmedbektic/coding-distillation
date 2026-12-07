import json
from pathlib import Path
from transformers import AutoTokenizer

students = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "falcon3_3b": "tiiuae/Falcon3-3B-Instruct",
    "qwen3_1.7b": "Qwen/Qwen3-1.7B",
    "falcon3_1b": "tiiuae/Falcon3-1B-Instruct",
}

teachers = ["qwen25", "qwencoder", "deepseek", "codegemma", "mistral", "codellama"]
data_dir = Path("/mnt/c/Users/bektic/Documents/Codex/2026-11-13/build-a-complete-runnable-python-research/outputs/coding-distillation/data-v3/distillation/unanimous_270")

for sname, smodel in students.items():
    tok = AutoTokenizer.from_pretrained(smodel)
    extra_kw = {"enable_thinking": False} if "Qwen3.5" in smodel else {}
    
    max_lens = {}
    for t in teachers:
        path = data_dir / f"{t}_consensus270_sft.jsonl"
        with open(path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        
        lens = []
        for r in rows:
            text = tok.apply_chat_template(r["messages"], add_generation_prompt=False, tokenize=False, **extra_kw)
            tokens = tok(text, add_special_tokens=False)["input_ids"]
            lens.append(len(tokens))
        max_lens[t] = max(lens)
    print(f"[{sname}] Max token lengths across 6 teachers: {max_lens} -> Overall max: {max(max_lens.values())}")
