"""
Compile comprehensive summary of all 24 distilled models and hybrid quantized variants
across all 6 teacher models and 5 memory footprint tiers.
"""

import json
from pathlib import Path

BASE_DIR = Path("outputs/coding-distillation")
DISTILL_DIR = BASE_DIR / "results-v3" / "distillation"

TEACHERS = ["qwen25", "qwencoder", "deepseek", "codegemma", "mistral", "codellama"]
STUDENTS = ["qwen35_4b", "falcon3_3b", "qwen3_1.7b", "falcon3_1b"]

TEACHER_DISPLAY = {
    "qwen25": "Qwen2.5 7B",
    "qwencoder": "Qwen2.5-Coder 7B",
    "deepseek": "DeepSeek-Coder 6.7B",
    "codegemma": "CodeGemma 7B",
    "mistral": "Mistral 7B v0.3",
    "codellama": "CodeLlama 7B",
}

STUDENT_DISPLAY = {
    "qwen35_4b": "Qwen3.5 4B",
    "falcon3_3b": "Falcon3 3B",
    "qwen3_1.7b": "Qwen3 1.7B",
    "falcon3_1b": "Falcon3 1B",
}

all_models = []

for t in TEACHERS:
    for s in STUDENTS:
        pair_key = f"{t}_{s}"
        pair_dir = DISTILL_DIR / pair_key
        train_rpt_path = pair_dir / "adapter" / "training_report.json"
        export_rpt_path = pair_dir / "gguf" / "export_report.json"

        if not train_rpt_path.exists():
            continue

        train_data = json.loads(train_rpt_path.read_text(encoding="utf-8"))
        export_data = json.loads(export_rpt_path.read_text(encoding="utf-8")) if export_rpt_path.exists() else {}

        # Extract initial and final loss
        step_losses = train_data.get("step_losses", [])
        init_loss = step_losses[0]["loss"] if step_losses else None
        final_loss = train_data.get("final_loss")
        loss_drop = round(init_loss - final_loss, 4) if init_loss and final_loss else None

        f16_size = export_data.get("f16", {}).get("size_gb")
        
        entry = {
            "key": pair_key,
            "teacher": t,
            "teacher_name": TEACHER_DISPLAY[t],
            "student": s,
            "student_name": STUDENT_DISPLAY[s],
            "training": {
                "epochs": train_data.get("epochs", 2),
                "steps": train_data.get("training_steps", 68),
                "init_loss": init_loss,
                "final_loss": final_loss,
                "loss_drop": loss_drop,
                "train_duration_s": train_data.get("train_duration_seconds"),
                "peak_vram_gb": train_data.get("peak_vram_gb"),
            },
            "export": {
                "f16_size_gb": f16_size,
                "models": export_data.get("models", {}),
            }
        }
        all_models.append(entry)

out_file = DISTILL_DIR / "comprehensive_distillation_summary.json"
out_file.write_text(json.dumps(all_models, indent=2), encoding="utf-8")
print(f"Compiled summary for {len(all_models)} models -> {out_file}")
