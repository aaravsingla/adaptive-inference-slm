# Adaptive Inference-Time Compute for Small Language Models

**Can a small model stop sampling early and stay as accurate?** Majority voting over several samples makes a small
language model more reliable, but it spends the same compute on easy and hard questions. This project draws extra
samples only when the first ones disagree. On 250 test questions, that used **39% fewer generated tokens** than voting
over a fixed 4 samples, with no loss of accuracy.

The model is `Qwen/Qwen2.5-0.5B-Instruct`. Its weights are frozen; nothing is trained.

![Accuracy against total generated tokens for the four strategies](outputs/test/plots/accuracy_vs_tokens.png)

## Results

250 held-out synthetic arithmetic questions. Token savings are relative to strategy B.

| Strategy | Rule | Correct | Accuracy | Tokens per question | Tokens saved |
|---|---|---|---|---|---|
| **A** Greedy | One greedy answer | 193 | 77.2% | 33.7 | n/a |
| **B** Majority of 4 | Vote over samples 1-4 | 204 | 81.6% | 135.7 | baseline |
| **C1** Strict agreement | Stop if samples 1 and 2 agree, otherwise vote over all 4 | 204 | 81.6% | 89.1 | **34.3%** |
| **C2** Early majority | Stop as soon as any answer has 2 votes | 207 | 82.8% | 83.2 | **38.7%** |

How to read these numbers:

- **The token saving is the result.** C2's 3 extra correct answers all come from tied votes (+1.2 points, 95% CI 0.0
  to +2.8), so they don't show that C2 is more accurate than B.
- **C1 always matches B's answer.** The voting rules guarantee it, so C1 measures savings only.
- **Agreement isn't proof.** On 12 of the 179 questions that stopped after two samples, both samples gave the same
  wrong answer.

The full method, statistics and limitations are in [report.md](report.md).

## How the comparison is kept fair

- **Shared samples.** Every strategy reads from the same pool per question: 1 greedy output and 4 sampled outputs
  (temperature 0.7, top-p 0.9, at most 96 new tokens). Differences come from the rules, not from luck in sampling.
- **No access to the answers.** The strategies never see reference answers, and tests enforce this.
- **Frozen before testing.** The configuration was fixed on a separate validation set of 50 questions.
- **Checked twice.** All metrics were recomputed from the raw logs by a separate script in
  `outputs/test/verification/`.

## Limitations

The questions are template arithmetic, and only one 0.5B model was tested, so the savings may not carry over to natural
word problems or larger models. Latency was measured one sample at a time on a laptop GPU.

## Setup

The real experiment needs Python 3.11 and an NVIDIA driver that supports CUDA 12.8. The commands below are for
Windows. On Linux, use `python3.11 -m venv .venv` and replace `.venv/Scripts/python.exe` with `.venv/bin/python`.

```bash
py -3.11 -m venv .venv
```

```bash
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

```bash
.venv/Scripts/python.exe scripts/preflight.py
```

`preflight.py` records the hardware and software in `outputs/environment.json`. It fails if
`torch.cuda.is_available()` is False. The model (about 1 GB) downloads to the Hugging Face cache on first use.

## Offline smoke test (mock model, no download, no GPU)

```bash
.venv/Scripts/python.exe -m pytest -q
```

```bash
.venv/Scripts/python.exe scripts/run_smoke_test.py
```

```bash
.venv/Scripts/python.exe scripts/run_experiment.py --smoke-test --split validation --max-eval-samples 5 --output-dir outputs/smoke_cli
```

The last command refuses to overwrite an existing output folder. To run it again, add `--resume` or delete
`outputs/smoke_cli/` first. Smoke-test outputs go to `outputs/smoke/` or `outputs/smoke_cli/`, never to the real
result folders. Code that
summarises results refuses to process mock outputs for the test split.

## Reproducing the experiment

1. Generate the dataset (fixed seed; writes `data/validation.jsonl` with 50 questions and `data/test.jsonl` with 250):

```bash
.venv/Scripts/python.exe -m src.data.generate_dataset
```

2. Validation run (uses `configs/final.yaml` if it exists, otherwise `configs/default.yaml`):

```bash
.venv/Scripts/python.exe scripts/run_experiment.py --split validation --output-dir outputs/validation
```

3. Test run (frozen config). If it is interrupted, run the same command again: `--resume` skips logged questions.

```bash
.venv/Scripts/python.exe scripts/run_experiment.py --split test --config configs/final.yaml --resume
```

4. Analysis from the saved logs (no GPU needed). The last command is the post-hoc sensitivity check described in the
   report:

```bash
.venv/Scripts/python.exe -m src.evaluation.run_evaluation --split test
```

```bash
.venv/Scripts/python.exe -m src.evaluation.error_analysis --split test
```

```bash
.venv/Scripts/python.exe scripts/plot_results.py --split test
```

```bash
.venv/Scripts/python.exe outputs/test/posthoc_parser_sensitivity.py
```

`run_experiment.py` options: `--smoke-test`, `--split {validation,test}`, `--max-eval-samples N`, `--seed N`
(base seed for sampled outputs), `--output-dir`, `--strategies A B C1 C2`, `--resume`, `--config`.

Sampled outputs use fixed seeds, but they are not guaranteed to be bitwise identical on other GPUs or library
versions.

## Output files (`outputs/<split>/`)

| File | Content |
|---|---|
| `generations.jsonl` | One row per generation: question id, sample index, seed, decoding settings, raw output, token count, stop reason, latency, parsed answer, validity. No reference answers. |
| `selections.jsonl` | One row per (strategy, question): samples used, selected answer or `failure`, tokens and latency charged, early stop. No reference answers. |
| `evaluations.jsonl` | Selections joined with reference answers and correctness. |
| `summary.json`, `summary.csv` | All metrics, paired bootstrap CIs, per-category accuracy, sample-budget curve. |
| `error_analysis.jsonl`, `error_analysis_counts.json` | Failure cases. |
| `run_info.json` | Config, model load time, peak GPU memory, generation wall time, library versions. |
| `plots/*.png` | Plots built from the files above. |
| `run.log` | Console log of the test run (model load time, progress, peak GPU memory). |
| `reproducibility_check.json` | 20 outputs regenerated in a new process and compared with the log (test only). |
| `posthoc_parser_sensitivity.py/.json` | Post-hoc check, run after results were seen, of how the answer-reading rules affect the results (test only; see report). |
| `verification/` | Independent recomputation of all metrics from the raw logs, and a comparison with `summary.json` (test only). |

Other records:
- `outputs/environment.json`: hardware and software.
- `outputs/phase4_check/NOTES.md`: prompt development on validation questions.
- `outputs/pytest_final.txt`: the final test run.

## Layout

```
configs/      default.yaml, final.yaml (frozen before the test run)
data/         validation.jsonl, test.jsonl
src/data/     generate_dataset.py
src/models/   load_model.py, mock_model.py
src/inference/ generate.py (generation, seeds, token counts, stop reason), strategies.py (A/B/C1/C2, no labels)
src/evaluation/ answer_parser.py, run_evaluation.py, metrics.py, error_analysis.py
src/utils/    logging.py
scripts/      preflight.py, run_smoke_test.py, run_experiment.py, plot_results.py
tests/        parser, strategies, policy isolation, generation, dataset
```

## License

[MIT](LICENSE)
