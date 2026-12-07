import sys
from pathlib import Path
sys.path.insert(0, str(Path("outputs/coding-distillation").resolve()))
import json
from src.prepare_sft_dataset import build_student_prompt, build_target_completion, STUDENT_SYSTEM_PROMPT

data_dir = Path("outputs/coding-distillation/data-v3")
teachers = [
    ("qwen2.5:7b-instruct-fp16", "qwen25"),
    ("qwen2.5-coder:7b-instruct-fp16", "qwencoder"),
    ("deepseek-coder:6.7b-instruct-fp16", "deepseek"),
    ("codegemma:7b-instruct-fp16", "codegemma"),
    ("mistral:7b-instruct-v0.3-fp16", "mistral"),
    ("codellama:7b-instruct-fp16", "codellama"),
]

corpus_file = data_dir / "problems" / "verified_corpus.jsonl"
corpus = {item["id"]: item for item in [json.loads(line) for line in corpus_file.open(encoding="utf-8")]}

# Find problems accepted by all 6 models
solvers_by_pid = {}
for pid in corpus:
    solvers = []
    for t_full, t_short in teachers:
        ts = t_full.replace(":", "_")
        rf = data_dir / "raw" / ts / "config_b" / pid / "record.json"
        if rf.exists():
            rec = json.loads(rf.read_text(encoding="utf-8"))
            if rec.get("status") == "accepted" and rec.get("accepted"):
                solvers.append(t_full)
    solvers_by_pid[pid] = solvers

unanimous_pids = sorted([pid for pid, s in solvers_by_pid.items() if len(s) == 6])
print(f"Total unanimous consensus problems: {len(unanimous_pids)}")

# Verify each teacher's records
for t_full, t_short in teachers:
    ts = t_full.replace(":", "_")
    valid_count = 0
    for pid in unanimous_pids:
        rf = data_dir / "raw" / ts / "config_b" / pid / "record.json"
        rec = json.loads(rf.read_text(encoding="utf-8"))
        expl = (rec.get("explanation") or "").strip()
        code = (rec.get("extracted_code") or "").strip()
        if expl and code and rec.get("status") == "accepted":
            valid_count += 1
    print(f"Teacher {t_full:34s} has {valid_count}/{len(unanimous_pids)} valid records")
