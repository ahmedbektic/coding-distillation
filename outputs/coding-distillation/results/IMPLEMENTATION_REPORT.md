# Implementation and verification report

Date: November 13, 2026 (America/Chicago).

The pipeline is implemented and the 1,000-problem common selection is prepared. No student training, 20-problem pilot, or full generation run was launched. Only the first two selected TACO training problems were sent to one teacher for the requested live integration test.

## Environment and automated tests

- Host Python: 3.11.9; sandbox Python: 3.11.11, base image pinned by digest.
- Docker Desktop Linux engine was started and its restricted execution image built.
- Ollama API version observed: 0.40.16.
- All six exact teacher tags were found with F16 quantization metadata. No replacement models were pulled or substituted.
- GPU observed: NVIDIA RTX 5060 Ti, 16,311MiB reported total memory. The FP16 Qwen load used approximately 14GB of GPU memory.
- **24 automated tests passed**, including nine actual Docker checks. See [test-report.txt](test-report.txt).
- Tests cover code extraction, malformed responses, actual TACO tag/output conventions, deduplication, evaluation exclusion, selection drift, retries, crash recovery, export structure, stdio/callable execution, wrong answers, CPU/time/memory/output limits, filesystem privileges and disabled networking.
- Live resume was verified at 10:18 AM after restarting stopped Docker/Ollama services: both saved terminal results were reused, with no new generation attempts. The failed preflight while Ollama was stopped remains in the logs and summaries as historical evidence.

## Prepared data

- Dataset: BAAI/TACO, commit `d593ed0a2becbbc952230bb89be09189bf1056dc`.
- 1,000 unique training problems, checked against all 1,000 TACO test records.
- 34 algorithm tags, 10 original source sites, 43 callable problems.
- 76,905 supplied test cases; no reference solutions were used for generation.
- Difficulty distribution: EASY 167; HARD 167; MEDIUM 167; MEDIUM_HARD 167; UNKNOWN_DIFFICULTY 166; VERY_HARD 166.
- Selection SHA-256: `8eb4daa20ff7d8f5c43029a00a38c06aca4b31f2d2147070311a4c119cb7d6e4`.
- Full distributions and eligibility exclusions: `data/problems/manifest.json`.
- Independent count/hash checks: `results/summaries/dataset-audit.json`.

Deduplication is based on normalized text and source URLs, not semantic equivalence. External benchmark exclusion files are supported but none were supplied. The result does not establish universal benchmark decontamination.

## Actual two-problem integration

Teacher: `qwen2.5:7b-instruct-fp16`, digest `59805ce4a4046be2d8f63231a78daacd2e66f5dccf1a64d0d138ebeeb26ff16c`.

| Problem ID prefix | Difficulty | Generation wall time | Tests | Outcome |
|---|---|---:|---:|---|
| 069fe65fcf | EASY | 134.625 seconds | 103 | Rejected: 93 wrong answers, 10 container timeouts |
| a49b9936ad | HARD | 25.015 seconds | 58 | Rejected: 52 wrong answers, 1 runtime error, 5 container timeouts |

The first generation included approximately 102 seconds of model loading. API responses, original output, extracted code, token/timing metadata, per-case measurements and errors are saved under `data/raw/qwen2.5_7b-instruct-fp16/`. The saved programs contain algorithmic errors; they were not repaired or replaced.

**Zero solutions were accepted.** All six export files exist and are currently empty. This is intentional: the integration produced no eligible training examples, and the other five teachers were not run. The summary explicitly distinguishes two rejected problems and 998 pending Qwen problems; every other teacher has 1,000 pending problems. Zero accepted records is not a completed 0/1,000 model score.

Fifteen cases hit the outer container timeout rather than the program CPU limit. These infrastructure failures remain visible and are conservatively rejected. The other cases already establish rejection for both generated programs. Future comparisons should report infrastructure failures separately, as the summary does, rather than interpret them as algorithmic inefficiency. The live integration confirms orchestration and rejection behavior, not a positive accepted real-TACO example. Positive execution paths were checked with actual Docker fixtures; export/checkpoint behavior was also covered by unit tests.

## Next commands

From the `coding-distillation` project directory, use the already-installed environment:

```powershell
# First run the requested 20-problem pilot. Existing two results are reused.
& ..\..\work\venv\Scripts\python.exe -m src.pipeline run --mode pilot --model qwen2.5:7b-instruct-fp16

# Then the same pilot across all six teachers.
& ..\..\work\venv\Scripts\python.exe -m src.pipeline run --mode pilot

# Start the full research generation explicitly when ready.
& ..\..\work\venv\Scripts\python.exe -m src.pipeline run --mode full
```

The full set implies up to 461,430 fresh test containers across all teachers. It can take several days. Calibrate resource policy and investigate container startup reliability during the pilot. Any policy change needs a new experiment directory; retain the original raw records and report the change. The README documents student-independent exports and future conversational formatting for both Qwen3 and Falcon3, without implementing training.
