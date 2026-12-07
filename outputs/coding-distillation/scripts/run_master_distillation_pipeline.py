"""
Master Orchestrator for the 24-Model Distillation + Hybrid Quantization Pipeline.

Executes:
1. LoRA Knowledge Distillation for 6 Teachers x 4 Students = 24 Distilled Models
   (Trained strictly on the 270 unanimous consensus problems).
2. Model Merging and F16 GGUF conversion.
3. Hybrid Quantization across memory footprint tiers:
   - Tier 4 Hybrid (~4.6 GB): 4B Student @ Q8_0
   - Tier 5 Hybrid (~2.8 GB): 4B Student @ Q4_K_M
   - Tier 5 Hybrid (~2.8 GB): 3B Student @ Q6_K
4. Registration and verification in Ollama.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List


TEACHERS = [
    "qwen25",
    "qwencoder",
    "deepseek",
    "codegemma",
    "mistral",
    "codellama",
]

STUDENTS = [
    "qwen35_4b",
    "falcon3_3b",
    "qwen3_1.7b",
    "falcon3_1b",
]

WSL_PROJECT_DIR = "/mnt/c/Users/bektic/Documents/Codex/2026-11-13/build-a-complete-runnable-python-research/outputs/coding-distillation"
BASE_DIR = Path(__file__).resolve().parent.parent


def unload_ollama_models() -> None:
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=5) as res:
            ps_data = json.loads(res.read())
            for m in ps_data.get("models", []):
                req = urllib.request.Request(
                    "http://127.0.0.1:11434/api/generate",
                    data=json.dumps({"model": m["name"], "keep_alive": 0}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req, timeout=5)
    except Exception:
        pass


def run_wsl_cmd(cmd_str: str) -> None:
    full_cmd = f"set -e; source ~/venvs/unsloth-qwen35/bin/activate; cd {WSL_PROJECT_DIR}; {cmd_str}"
    proc = subprocess.run(["wsl.exe", "-d", "Ubuntu", "bash", "-lc", full_cmd])
    if proc.returncode != 0:
        raise RuntimeError(f"WSL command failed with return code {proc.returncode}: {cmd_str}")


def test_ollama_model(model_name: str) -> bool:
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:11434/api/generate",
            data=json.dumps({"model": model_name, "prompt": "def add(a, b):", "stream": False}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as res:
            data = json.loads(res.read())
            resp_text = data.get("response", "")
            return len(resp_text) > 0
    except Exception as e:
        print(f"[WARN] Ollama test generation for {model_name} failed: {e}", flush=True)
        return False


def register_ollama_models(gguf_dir: Path, export_report: dict) -> Dict[str, bool]:
    registration_status = {}
    models_dict = export_report.get("models", {})
    for model_name, info in models_dict.items():
        modelfile_path = Path(info["modelfile"])
        # Use filename relative to gguf_dir
        print(f"[OLLAMA] Creating {model_name} from {modelfile_path.name} in {gguf_dir}...", flush=True)
        proc = subprocess.run(
            ["ollama", "create", model_name, "-f", modelfile_path.name],
            cwd=str(gguf_dir),
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(f"[ERROR] Failed to create {model_name}: {proc.stderr}", flush=True)
            registration_status[model_name] = False
            continue

        # Test generation
        ok = test_ollama_model(model_name)
        registration_status[model_name] = ok
        print(f"[OLLAMA] {model_name} registered and tested: {'SUCCESS' if ok else 'CHECK FAILED'}", flush=True)
    return registration_status


def main() -> None:
    parser = argparse.ArgumentParser(description="Master Distillation & Hybrid Quantization Pipeline")
    parser.add_argument("--teachers", nargs="+", default=TEACHERS, choices=TEACHERS)
    parser.add_argument("--students", nargs="+", default=STUDENTS, choices=STUDENTS)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-export", action="store_true")
    parser.add_argument("--skip-ollama", action="store_true")

    args = parser.parse_args()

    results_dir = BASE_DIR / "results-v3" / "distillation"
    results_dir.mkdir(parents=True, exist_ok=True)
    status_file = results_dir / "master_distillation_status.json"

    master_status: Dict[str, Any] = {}
    if status_file.exists():
        try:
            master_status = json.loads(status_file.read_text(encoding="utf-8"))
        except Exception:
            master_status = {}

    total_pairs = len(args.teachers) * len(args.students)
    pair_idx = 0
    start_all = time.perf_counter()

    print(f"\n{'='*70}", flush=True)
    print(f"STARTING MASTER DISTILLATION PIPELINE", flush=True)
    print(f"Teachers ({len(args.teachers)}): {', '.join(args.teachers)}", flush=True)
    print(f"Students ({len(args.students)}): {', '.join(args.students)}", flush=True)
    print(f"Total Distilled Models: {total_pairs}", flush=True)
    print(f"Training Epochs: {args.epochs} (270 unanimous consensus problems)", flush=True)
    if args.smoke_steps > 0:
        print(f"MODE: SMOKE TEST ({args.smoke_steps} steps)", flush=True)
    print(f"{'='*70}\n", flush=True)

    for teacher in args.teachers:
        for student in args.students:
            pair_idx += 1
            key = f"{teacher}_{student}"
            print(f"\n-------------------------------------------------------------", flush=True)
            print(f"[{pair_idx}/{total_pairs}] Processing {key.upper()}", flush=True)
            print(f"-------------------------------------------------------------", flush=True)

            model_dir = results_dir / key
            adapter_dir = model_dir / "adapter"
            merged_dir = model_dir / "merged_16bit"
            gguf_dir = model_dir / "gguf"
            train_report_path = adapter_dir / "training_report.json"
            export_report_path = gguf_dir / "export_report.json"

            if key not in master_status:
                master_status[key] = {
                    "teacher": teacher,
                    "student": student,
                    "train_status": "PENDING",
                    "export_status": "PENDING",
                    "ollama_status": "PENDING",
                }

            # 1. Training
            if not args.skip_train:
                if train_report_path.exists() and args.smoke_steps == 0:
                    try:
                        rpt = json.loads(train_report_path.read_text(encoding="utf-8"))
                        if rpt.get("status") == "COMPLETED":
                            print(f"[TRAIN] Already completed for {key}. Loss: {rpt.get('final_loss')}", flush=True)
                            master_status[key]["train_status"] = "COMPLETED"
                            master_status[key]["train_report"] = rpt
                    except Exception:
                        pass

                if master_status[key]["train_status"] != "COMPLETED":
                    unload_ollama_models()
                    train_cmd = (
                        f"python -m src.train_multi_distill "
                        f"--teacher {teacher} "
                        f"--student {student} "
                        f"--epochs {args.epochs} "
                        f"--smoke-steps {args.smoke_steps} "
                        f"--output-dir results-v3/distillation/{key}/adapter"
                    )
                    t0 = time.perf_counter()
                    run_wsl_cmd(train_cmd)
                    elapsed = round(time.perf_counter() - t0, 2)
                    if train_report_path.exists():
                        rpt = json.loads(train_report_path.read_text(encoding="utf-8"))
                        master_status[key]["train_status"] = "COMPLETED"
                        master_status[key]["train_report"] = rpt
                    else:
                        master_status[key]["train_status"] = "COMPLETED_NO_REPORT"
                    master_status[key]["train_wall_seconds"] = elapsed

            # Save status
            status_file.write_text(json.dumps(master_status, indent=2), encoding="utf-8")

            # 2. Export & Hybrids
            if not args.skip_export:
                if export_report_path.exists() and args.smoke_steps == 0:
                    try:
                        rpt = json.loads(export_report_path.read_text(encoding="utf-8"))
                        if "models" in rpt:
                            print(f"[EXPORT] Already completed for {key}. Models: {list(rpt['models'].keys())}", flush=True)
                            master_status[key]["export_status"] = "COMPLETED"
                            master_status[key]["export_report"] = rpt
                    except Exception:
                        pass

                if master_status[key]["export_status"] != "COMPLETED":
                    export_cmd = (
                        f"python -m src.export_multi_distill "
                        f"--teacher {teacher} "
                        f"--student {student} "
                        f"--adapter-dir results-v3/distillation/{key}/adapter "
                        f"--merged-dir results-v3/distillation/{key}/merged_16bit "
                        f"--gguf-dir results-v3/distillation/{key}/gguf"
                    )
                    t0 = time.perf_counter()
                    run_wsl_cmd(export_cmd)
                    elapsed = round(time.perf_counter() - t0, 2)
                    if export_report_path.exists():
                        rpt = json.loads(export_report_path.read_text(encoding="utf-8"))
                        master_status[key]["export_status"] = "COMPLETED"
                        master_status[key]["export_report"] = rpt
                    else:
                        master_status[key]["export_status"] = "COMPLETED_NO_REPORT"
                    master_status[key]["export_wall_seconds"] = elapsed

            # Save status
            status_file.write_text(json.dumps(master_status, indent=2), encoding="utf-8")

            # 3. Ollama Registration
            if not args.skip_ollama and export_report_path.exists():
                rpt = json.loads(export_report_path.read_text(encoding="utf-8"))
                reg_status = register_ollama_models(gguf_dir, rpt)
                master_status[key]["ollama_status"] = reg_status

            status_file.write_text(json.dumps(master_status, indent=2), encoding="utf-8")

    total_all = round(time.perf_counter() - start_all, 2)
    print(f"\n{'='*70}", flush=True)
    print(f"MASTER PIPELINE EXECUTION COMPLETE IN {total_all}s", flush=True)
    print(f"Status file: {status_file}", flush=True)
    print(f"{'='*70}\n", flush=True)


if __name__ == "__main__":
    main()
