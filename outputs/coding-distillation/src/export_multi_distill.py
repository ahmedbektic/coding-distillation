"""
Universal LoRA merge, GGUF conversion, hybrid quantization, and Ollama Modelfile generator
for all 24 distilled models and their hybrid counterparts across 5 memory footprint tiers.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


STUDENT_MODEL_MAP = {
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "falcon3_3b": "tiiuae/Falcon3-3B-Instruct",
    "qwen3_1.7b": "Qwen/Qwen3-1.7B",
    "falcon3_1b": "tiiuae/Falcon3-1B-Instruct",
}

QWEN_MODELFILE_TEMPLATE = """FROM {gguf_path}

TEMPLATE \"\"\"{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{ end }}}}{{{{- range $i, $_ := .Messages }}}}{{{{- $last := eq (len (slice $.Messages $i)) 1 }}}}{{{{- if eq .Role "user" }}}}<|im_start|>user
{{{{ .Content }}}}<|im_end|>
{{{{ else if eq .Role "assistant" }}}}<|im_start|>assistant
{{{{ if (and $last .Thinking) }}}}<think>
{{{{ .Thinking }}}}
</think>

{{{{ end }}}}{{{{ .Content }}}}{{{{ if not $last }}}}<|im_end|>
{{{{ end }}}}{{{{ end }}}}{{{{- if and $last (ne .Role "assistant") }}}}<|im_start|>assistant
{{{{ if and $.IsThinkSet $.Think }}}}<think>
{{{{ else }}}}<think>

</think>

{{{{ end }}}}{{{{ end }}}}{{{{- end }}}}\"\"\"

PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 4096
"""

FALCON_MODELFILE_TEMPLATE = """FROM {gguf_path}

TEMPLATE \"\"\"{{{{- range $i, $_ := .Messages }}}}
{{{{- $last := eq (len (slice $.Messages $i)) 1 -}}}}
<|{{{{ .Role }}}}|>
{{{{ .Content }}}}{{{{ if not $last }}}}
{{{{ end }}}}
{{{{- if and (ne .Role "assistant") $last }}}}<|assistant|>
{{{{ end }}}}
{{{{- end }}}}\"\"\"

PARAMETER stop "<|system|>"
PARAMETER stop "<|user|>"
PARAMETER stop "<|end|>"
PARAMETER stop "<|assistant|>"
PARAMETER stop "<|endoftext|>"
PARAMETER temperature 0.2
PARAMETER top_p 0.9
PARAMETER top_k 40
PARAMETER num_ctx 4096
"""


def merge_adapter(
    student: str,
    adapter_dir: Path,
    merged_dir: Path,
) -> dict:
    t0 = time.perf_counter()
    model_id = STUDENT_MODEL_MAP[student]
    print(f"[MERGE] Loading base model {model_id} on CPU in BF16...", flush=True)

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
    )
    print(f"[MERGE] Attaching adapter from {adapter_dir}...", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    
    print(f"[MERGE] Merging adapter and saving to {merged_dir}...", flush=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged = peft_model.merge_and_unload()
    merged.save_pretrained(str(merged_dir))

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(merged_dir))

    for fname in ("chat_template.jinja", "processor_config.json", "tokenizer_config.json", "tokenizer.json"):
        src = adapter_dir / fname
        dst = merged_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    elapsed = round(time.perf_counter() - t0, 2)
    total_bytes = sum(p.stat().st_size for p in merged_dir.iterdir() if p.is_file())
    safetensors = sorted(p.name for p in merged_dir.glob("*.safetensors"))

    info = {
        "merged_dir": str(merged_dir),
        "merge_seconds": elapsed,
        "safetensors_files": safetensors,
        "total_size_gb": round(total_bytes / 1024**3, 3),
    }
    print(f"[MERGE] Finished in {elapsed}s: total size {info['total_size_gb']} GB", flush=True)
    return info


def convert_to_gguf(
    student: str,
    merged_dir: Path,
    gguf_path: Path,
    llama_cpp_dir: Path = Path.home() / "llama.cpp",
) -> dict:
    t0 = time.perf_counter()
    gguf_path.parent.mkdir(parents=True, exist_ok=True)
    converter = llama_cpp_dir / "convert_hf_to_gguf.py"

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    gguf_py_dir = llama_cpp_dir / "gguf-py"
    env["PYTHONPATH"] = f"{llama_cpp_dir}:{gguf_py_dir}:{existing_pp}" if existing_pp else f"{llama_cpp_dir}:{gguf_py_dir}"

    if student == "qwen35_4b":
        helper_code = (
            "import sys; "
            "import convert_hf_to_gguf as conv; "
            "import conversion.qwen as cq; "
            "cq.Qwen3_5TextModel._SHARED_INPUT_MERGES = (); "
            "sys.argv = ['convert_hf_to_gguf.py', sys.argv[1], '--outfile', sys.argv[2], '--outtype', sys.argv[3]]; "
            "conv.main()"
        )
        cmd = [sys.executable, "-c", helper_code, str(merged_dir), str(gguf_path), "f16"]
        print(f"[GGUF] Converting Qwen3.5 with Ollama unfused tensor compatibility...", flush=True)
    else:
        cmd = [
            sys.executable,
            str(converter),
            str(merged_dir),
            "--outfile",
            str(gguf_path),
            "--outtype",
            "f16",
        ]
        print(f"[GGUF] Converting {student} to F16 GGUF...", flush=True)

    subprocess.run(cmd, env=env, check=True)
    elapsed = round(time.perf_counter() - t0, 2)
    size_gb = round(gguf_path.stat().st_size / 1024**3, 3)
    info = {
        "gguf_path": str(gguf_path),
        "outtype": "f16",
        "size_gb": size_gb,
        "seconds": elapsed,
    }
    print(f"[GGUF] Finished in {elapsed}s: {size_gb} GB -> {gguf_path}", flush=True)
    return info


def quantize_gguf(
    input_gguf: Path,
    output_gguf: Path,
    quant_type: str,
    llama_quantize_bin: Path = Path.home() / "llama.cpp" / "build" / "bin" / "llama-quantize",
    nthreads: int = 8,
) -> dict:
    t0 = time.perf_counter()
    output_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(llama_quantize_bin),
        str(input_gguf),
        str(output_gguf),
        quant_type,
        str(nthreads),
    ]
    print(f"[QUANT] Quantizing {input_gguf.name} -> {output_gguf.name} ({quant_type})...", flush=True)
    subprocess.run(cmd, check=True)
    elapsed = round(time.perf_counter() - t0, 2)
    size_gb = round(output_gguf.stat().st_size / 1024**3, 3)
    info = {
        "gguf_path": str(output_gguf),
        "quant_type": quant_type,
        "size_gb": size_gb,
        "seconds": elapsed,
    }
    print(f"[QUANT] Finished in {elapsed}s: {size_gb} GB -> {output_gguf}", flush=True)
    return info


def write_modelfile(
    student: str,
    gguf_path: Path,
    modelfile_path: Path,
) -> None:
    template_str = QWEN_MODELFILE_TEMPLATE if "qwen" in student else FALCON_MODELFILE_TEMPLATE
    # In Modelfile, relative filename is sufficient when ollama create is executed from the folder
    content = template_str.format(gguf_path=gguf_path.name)
    modelfile_path.write_text(content, encoding="utf-8", newline="\n")


def export_pipeline(
    teacher: str,
    student: str,
    adapter_dir: Path,
    merged_dir: Path,
    gguf_dir: Path,
    skip_merge: bool = False,
    export_hybrids: bool = True,
) -> dict:
    t_start = time.perf_counter()
    results: Dict[str, Any] = {
        "teacher": teacher,
        "student": student,
        "models": {},
    }

    # 1. Merge
    if not skip_merge or not (merged_dir / "config.json").exists():
        results["merge"] = merge_adapter(student, adapter_dir, merged_dir)
    else:
        print(f"[MERGE] Skipping merge; existing checkpoint found at {merged_dir}", flush=True)

    # 2. Base F16 GGUF
    base_f16_name = f"distill-{teacher}-{student}-f16.gguf"
    base_f16_path = gguf_dir / base_f16_name
    if not base_f16_path.exists():
        results["f16"] = convert_to_gguf(student, merged_dir, base_f16_path)
    else:
        print(f"[GGUF] F16 GGUF already exists at {base_f16_path}", flush=True)
        results["f16"] = {"gguf_path": str(base_f16_path), "size_gb": round(base_f16_path.stat().st_size / 1024**3, 3)}

    # Modelfile for F16
    f16_modelfile = gguf_dir / f"Modelfile.distill-{teacher}-{student}-f16"
    write_modelfile(student, base_f16_path, f16_modelfile)
    results["models"][f"distill-{teacher}-{student}:f16"] = {
        "gguf": str(base_f16_path),
        "modelfile": str(f16_modelfile),
        "size_gb": results["f16"]["size_gb"],
        "tier": "Tier 2 (4B)" if student == "qwen35_4b" else ("Tier 3 (3B)" if student == "falcon3_3b" else ("Tier 4 (2B)" if student == "qwen3_1.7b" else "Tier 5 (1B)")),
        "type": "Pure Distillation (FP16 Student)",
    }

    # 3. Hybrids
    if export_hybrids:
        if student == "qwen35_4b":
            # Tier 4 Hybrid: 4B Student @ Q8_0 (~4.6 GB)
            q8_name = f"distill-{teacher}-qwen35_4b-q8_0.gguf"
            q8_path = gguf_dir / q8_name
            if not q8_path.exists():
                results["q8_0"] = quantize_gguf(base_f16_path, q8_path, "Q8_0")
            else:
                results["q8_0"] = {"gguf_path": str(q8_path), "size_gb": round(q8_path.stat().st_size / 1024**3, 3)}
            q8_modelfile = gguf_dir / f"Modelfile.distill-{teacher}-qwen35_4b-q8_0"
            write_modelfile(student, q8_path, q8_modelfile)
            results["models"][f"distill-{teacher}-qwen35-4b:q8_0"] = {
                "gguf": str(q8_path),
                "modelfile": str(q8_modelfile),
                "size_gb": results["q8_0"]["size_gb"],
                "tier": "Tier 4 (2B Footprint)",
                "type": "Hybrid (4B Distilled + Q8_0 Quantized)",
            }

            # Tier 5 Hybrid: 4B Student @ Q4_K_M (~2.8 GB)
            q4_name = f"distill-{teacher}-qwen35_4b-q4_k_m.gguf"
            q4_path = gguf_dir / q4_name
            if not q4_path.exists():
                results["q4_k_m"] = quantize_gguf(base_f16_path, q4_path, "Q4_K_M")
            else:
                results["q4_k_m"] = {"gguf_path": str(q4_path), "size_gb": round(q4_path.stat().st_size / 1024**3, 3)}
            q4_modelfile = gguf_dir / f"Modelfile.distill-{teacher}-qwen35_4b-q4_k_m"
            write_modelfile(student, q4_path, q4_modelfile)
            results["models"][f"distill-{teacher}-qwen35-4b:q4_k_m"] = {
                "gguf": str(q4_path),
                "modelfile": str(q4_modelfile),
                "size_gb": results["q4_k_m"]["size_gb"],
                "tier": "Tier 5 (1B Footprint)",
                "type": "Hybrid (4B Distilled + Q4_K_M Quantized)",
            }

        elif student == "falcon3_3b":
            # Tier 5 Alternate Hybrid: 3B Student @ Q6_K (~2.8 GB)
            q6_name = f"distill-{teacher}-falcon3_3b-q6_k.gguf"
            q6_path = gguf_dir / q6_name
            if not q6_path.exists():
                results["q6_k"] = quantize_gguf(base_f16_path, q6_path, "Q6_K")
            else:
                results["q6_k"] = {"gguf_path": str(q6_path), "size_gb": round(q6_path.stat().st_size / 1024**3, 3)}
            q6_modelfile = gguf_dir / f"Modelfile.distill-{teacher}-falcon3_3b-q6_k"
            write_modelfile(student, q6_path, q6_modelfile)
            results["models"][f"distill-{teacher}-falcon3-3b:q6_k"] = {
                "gguf": str(q6_path),
                "modelfile": str(q6_modelfile),
                "size_gb": results["q6_k"]["size_gb"],
                "tier": "Tier 5 (1B Footprint)",
                "type": "Hybrid (3B Distilled + Q6_K Quantized)",
            }

    results["total_export_seconds"] = round(time.perf_counter() - t_start, 2)
    report_file = gguf_dir / "export_report.json"
    report_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote export report to {report_file}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Universal LoRA merge, GGUF export, and hybrid quantizer.")
    parser.add_argument("--teacher", required=True)
    parser.add_argument("--student", required=True, choices=list(STUDENT_MODEL_MAP.keys()))
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--merged-dir", type=Path, default=None)
    parser.add_argument("--gguf-dir", type=Path, default=None)
    parser.add_argument("--skip-merge", action="store_true")
    parser.add_argument("--no-hybrids", action="store_true")

    args = parser.parse_args()

    base_results = Path(f"results-v3/distillation/{args.teacher}_{args.student}")
    if not base_results.parent.exists():
        base_results = Path(f"outputs/coding-distillation/results-v3/distillation/{args.teacher}_{args.student}")
    adapter_dir = args.adapter_dir or (base_results / "adapter")
    merged_dir = args.merged_dir or (base_results / "merged_16bit")
    gguf_dir = args.gguf_dir or (base_results / "gguf")

    export_pipeline(
        teacher=args.teacher,
        student=args.student,
        adapter_dir=adapter_dir,
        merged_dir=merged_dir,
        gguf_dir=gguf_dir,
        skip_merge=args.skip_merge,
        export_hybrids=not args.no_hybrids,
    )


if __name__ == "__main__":
    main()
