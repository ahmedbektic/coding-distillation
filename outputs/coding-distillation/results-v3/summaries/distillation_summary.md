# Coding Distillation Revised Experiment Report

## Overview
This report summarizes results for the two distillation configurations across FP16 teacher models:
- **Configuration A (`reference_explanation_distillation`)**: Teachers explain verified reference solutions.
- **Configuration B (`independent_solution_distillation`)**: Teachers independently solve problems, verified via fail-fast Docker validation before explanation.

## Summary Results

### Teacher: `qwen2.5:7b-instruct-fp16`
#### Configuration A (Reference Explanation Distillation)
- **Evaluated Problems**: 1000
- **Accepted Explanations**: 994 (99.4%)
- **Total Generation Time**: 14751.06s (avg: 14.75s/problem)

#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 624 (62.4%)
- **Rejection Breakdown**: {"accepted": 624, "wrong_answer": 321, "incompatible_function_signature": 4, "runtime_error": 34, "explanation_rejected": 4, "extraction_error": 4, "cpu_limit": 8, "syntax_error": 1}
- **Code Generation Time**: 11825.65s
- **Validation Time (Fail-Fast)**: 2758.52s
- **Explanation Generation Time**: 8976.96s
- **Max Case CPU Time**: 3.393s
- **Max Case Peak RSS**: 18560 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `mistral:7b-instruct-v0.3-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 413 (41.3%)
- **Rejection Breakdown**: {"accepted": 413, "wrong_answer": 430, "runtime_error": 115, "incompatible_function_signature": 9, "extraction_error": 23, "cpu_limit": 6, "explanation_rejected": 1, "memory_limit": 2, "output_limit": 1}
- **Code Generation Time**: 43988.58s
- **Validation Time (Fail-Fast)**: 1949.20s
- **Explanation Generation Time**: 10192.04s
- **Max Case CPU Time**: 3.221s
- **Max Case Peak RSS**: 510760 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `deepseek-coder:6.7b-instruct-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 593 (59.3%)
- **Rejection Breakdown**: {"accepted": 593, "wrong_answer": 309, "runtime_error": 50, "extraction_error": 27, "explanation_rejected": 6, "cpu_limit": 5, "incompatible_function_signature": 9, "generation_error": 1}
- **Code Generation Time**: 43320.67s
- **Validation Time (Fail-Fast)**: 1657.89s
- **Explanation Generation Time**: 17072.97s
- **Max Case CPU Time**: 3.340s
- **Max Case Peak RSS**: 17556 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `codellama:7b-instruct-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 376 (37.6%)
- **Rejection Breakdown**: {"accepted": 376, "runtime_error": 78, "wrong_answer": 465, "extraction_error": 51, "incompatible_function_signature": 13, "cpu_limit": 7, "execution_timeout": 2, "syntax_error": 2, "explanation_rejected": 2, "generation_error": 3, "output_limit": 1}
- **Code Generation Time**: 45519.23s
- **Validation Time (Fail-Fast)**: 1666.64s
- **Explanation Generation Time**: 8597.19s
- **Max Case CPU Time**: 3.695s
- **Max Case Peak RSS**: 412940 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `llama2:7b-chat-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 125 (12.5%)
- **Rejection Breakdown**: {"wrong_answer": 410, "accepted": 125, "runtime_error": 213, "extraction_error": 225, "incompatible_function_signature": 15, "generation_error": 2, "cpu_limit": 9, "syntax_error": 1}
- **Code Generation Time**: 49191.21s
- **Validation Time (Fail-Fast)**: 1365.67s
- **Explanation Generation Time**: 3208.40s
- **Max Case CPU Time**: 3.255s
- **Max Case Peak RSS**: 146732 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `qwen2.5-coder:7b-instruct-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 627 (62.7%)
- **Rejection Breakdown**: {"accepted": 627, "wrong_answer": 308, "runtime_error": 42, "cpu_limit": 15, "explanation_rejected": 8}
- **Code Generation Time**: 10939.91s
- **Validation Time (Fail-Fast)**: 1960.95s
- **Explanation Generation Time**: 10908.88s
- **Max Case CPU Time**: 3.125s
- **Max Case Peak RSS**: 17440 KB
- **Docker Infrastructure Failures**: 0

### Teacher: `codegemma:7b-instruct-fp16`
#### Configuration B (Independent Solution Distillation)
- **Evaluated Problems**: 1000
- **Independently Solved & Accepted**: 473 (47.3%)
- **Rejection Breakdown**: {"accepted": 473, "wrong_answer": 422, "extraction_error": 9, "cpu_limit": 10, "runtime_error": 63, "generation_error": 21, "memory_limit": 1, "explanation_rejected": 1}
- **Code Generation Time**: 75507.84s
- **Validation Time (Fail-Fast)**: 1630.77s
- **Explanation Generation Time**: 28792.77s
- **Max Case CPU Time**: 3.469s
- **Max Case Peak RSS**: 513292 KB
- **Docker Infrastructure Failures**: 0
