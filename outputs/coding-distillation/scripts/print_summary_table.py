import json
from pathlib import Path

p = Path("outputs/coding-distillation/results-v3/distillation/comprehensive_distillation_summary.json")
data = json.loads(p.read_text(encoding="utf-8"))

print(f"{'Teacher':<20} {'Student':<15} {'Init Loss':<10} {'Final Loss':<10} {'Loss Drop':<10} {'Train (s)':<10} {'VRAM (GB)':<10} {'Size (GB)':<10}")
print("="*95)
for m in data:
    t = m["teacher_name"]
    s = m["student_name"]
    tr = m["training"]
    ex = m["export"]
    print(f"{t:<20} {s:<15} {str(tr.get('init_loss')):<10} {str(tr.get('final_loss')):<10} {str(tr.get('loss_drop')):<10} {str(tr.get('train_duration_s')):<10} {str(tr.get('peak_vram_gb')):<10} {str(ex.get('f16_size_gb')):<10}")
