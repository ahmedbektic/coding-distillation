# Cross-Model Consensus & Difficulty Analysis (Configuration B)

Evaluated across **6 teacher models** on the **1000-problem verified corpus**.

## 1. Consensus Distribution (How many models solved each problem)

| Models Solved | Problem Count | Percentage | Interpretation |
|---|---|---|---|
| **6 / 6** | **268** | **26.8%** | Universal / Easiest (All 6 models solved) |
| **5 / 6** | **126** | **12.6%** | Near-Universal (5 of 6 solved — 1 missed) |
| **4 / 6** | **102** | **10.2%** | High Consensus (4 of 6 solved — 2 missed) |
| **3 / 6** | **54** | **5.4%** | High Consensus (3 of 6 solved — 3 missed) |
| **2 / 6** | **99** | **9.9%** | Challenging (Only 2 models solved) |
| **1 / 6** | **100** | **10.0%** | Hard / Specialized (Only 1 model solved) |
| **0 / 6** | **251** | **25.1%** | Unsolved / Toughest (0 models solved) |

## 2. Individual Model Performance

| Teacher Model | Evaluated | Solved & Accepted | Acceptance Rate |
|---|---|---|---|
| `qwen2.5:7b-instruct-fp16` | 1000 / 1000 | **624** | **62.4%** |
| `qwen2.5-coder:7b-instruct-fp16` | 1000 / 1000 | **627** | **62.7%** |
| `deepseek-coder:6.7b-instruct-fp16` | 1000 / 1000 | **593** | **59.3%** |
| `codegemma:7b-instruct-fp16` | 1000 / 1000 | **473** | **47.3%** |
| `mistral:7b-instruct-v0.3-fp16` | 1000 / 1000 | **413** | **41.3%** |
| `codellama:7b-instruct-fp16` | 1000 / 1000 | **376** | **37.6%** |

## 3. Targeted Retry Opportunities (Problems Solved by 3, 4, 5 Models)

A total of **282 problems** have high multi-model consensus (solved by 3, 4, 5 models). These represent prime candidates for recovery via expanded feedback attempts (5 attempts), as they have been independently verified as solvable by multiple 7B teachers.

| Model | Missed High-Consensus Problems | Potential Yield Boost |
|---|---|---|
| `qwen2.5:7b-instruct-fp16` | **18 problems** | 624 -> up to 642 (+1.8%) |
| `qwen2.5-coder:7b-instruct-fp16` | **10 problems** | 627 -> up to 637 (+1.0%) |
| `deepseek-coder:6.7b-instruct-fp16` | **30 problems** | 593 -> up to 623 (+3.0%) |
| `codegemma:7b-instruct-fp16` | **102 problems** | 473 -> up to 575 (+10.2%) |
| `mistral:7b-instruct-v0.3-fp16` | **151 problems** | 413 -> up to 564 (+15.1%) |
| `codellama:7b-instruct-fp16` | **181 problems** | 376 -> up to 557 (+18.1%) |
