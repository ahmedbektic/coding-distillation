import sys
from pathlib import Path
sys.path.insert(0, str(Path("outputs/coding-distillation").resolve()))

import json
from src.prepare_sft_dataset import build_student_prompt, build_target_completion, STUDENT_SYSTEM_PROMPT

data_dir = Path("outputs/coding-distillation/data-v3")
out_dir = data_dir / "distillation" / "unanimous_270"
out_dir.mkdir(parents=True, exist_ok=True)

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

# 1. Identify the 270 unanimous problems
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

# Save the consensus IDs list
(out_dir / "unanimous_270_pids.json").write_text(json.dumps(unanimous_pids, indent=2), encoding="utf-8")

# 2. Build SFT dataset for each teacher
for t_full, t_short in teachers:
    ts = t_full.replace(":", "_")
    dataset_file = out_dir / f"{t_short}_consensus270_sft.jsonl"
    records = []
    
    for pid in unanimous_pids:
        problem = corpus[pid]
        rf = data_dir / "raw" / ts / "config_b" / pid / "record.json"
        rec = json.loads(rf.read_text(encoding="utf-8"))
        
        expl = rec["explanation"].strip()
        code = rec["extracted_code"].strip()
        
        prompt, signature = build_student_prompt(problem)
        completion = build_target_completion(expl, code)
        
        entry = {
            "problem_id": pid,
            "teacher": t_full,
            "teacher_short": t_short,
            "source": problem.get("source", "unknown"),
            "difficulty": problem.get("difficulty", "unknown"),
            "signature": signature,
            "system": STUDENT_SYSTEM_PROMPT,
            "prompt": prompt,
            "completion": completion,
            "messages": [
                {"role": "system", "content": STUDENT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": completion}
            ]
        }
        records.append(entry)
    
    with dataset_file.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
            
    print(f"Generated {dataset_file.name}: {len(records)} examples")

print("All 6 unanimous distillation datasets generated successfully!")
