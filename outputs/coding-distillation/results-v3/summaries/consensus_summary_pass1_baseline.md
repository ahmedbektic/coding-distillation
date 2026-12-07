# Cross-Model Consensus & Difficulty Analysis (Configuration B)

Evaluated across **6 teacher models** on the **1000-problem verified corpus**.

## 1. Consensus Distribution (How many models solved each problem)

| Models Solved | Problem Count | Percentage | Interpretation |
|---|---|---|---|
| **6 / 6** | **183** | **18.3%** | Universal / Easiest (All 6 models solved) |
| **5 / 6** | **119** | **11.9%** | Near-Universal (5 of 6 solved — 1 missed) |
| **4 / 6** | **115** | **11.5%** | High Consensus (4 of 6 solved — 2 missed) |
| **3 / 6** | **133** | **13.3%** | High Consensus (3 of 6 solved — 3 missed) |
| **2 / 6** | **99** | **9.9%** | Challenging (Only 2 models solved) |
| **1 / 6** | **100** | **10.0%** | Hard / Specialized (Only 1 model solved) |
| **0 / 6** | **251** | **25.1%** | Unsolved / Toughest (0 models solved) |

## 2. Individual Model Performance

| Teacher Model | Evaluated | Solved & Accepted | Acceptance Rate |
|---|---|---|---|
| `qwen2.5:7b-instruct-fp16` | 1000 / 1000 | **606** | **60.6%** |
| `qwen2.5-coder:7b-instruct-fp16` | 1000 / 1000 | **606** | **60.6%** |
| `deepseek-coder:6.7b-instruct-fp16` | 1000 / 1000 | **558** | **55.8%** |
| `codegemma:7b-instruct-fp16` | 1000 / 1000 | **436** | **43.6%** |
| `mistral:7b-instruct-v0.3-fp16` | 1000 / 1000 | **339** | **33.9%** |
| `codellama:7b-instruct-fp16` | 1000 / 1000 | **305** | **30.5%** |

## 3. Targeted Retry Opportunities (Problems Solved by 3, 4, 5 Models)

A total of **367 problems** have high multi-model consensus (solved by 3, 4, 5 models). These represent prime candidates for recovery via expanded feedback attempts (5 attempts), as they have been independently verified as solvable by multiple 7B teachers.

| Model | Missed High-Consensus Problems | Potential Yield Boost |
|---|---|---|
| `qwen2.5:7b-instruct-fp16` | **36 problems** | 606 -> up to 642 (+3.6%) |
| `qwen2.5-coder:7b-instruct-fp16` | **31 problems** | 606 -> up to 637 (+3.1%) |
| `deepseek-coder:6.7b-instruct-fp16` | **65 problems** | 558 -> up to 623 (+6.5%) |
| `codegemma:7b-instruct-fp16` | **139 problems** | 436 -> up to 575 (+13.9%) |
| `mistral:7b-instruct-v0.3-fp16` | **225 problems** | 339 -> up to 564 (+22.5%) |
| `codellama:7b-instruct-fp16` | **252 problems** | 305 -> up to 557 (+25.2%) |
