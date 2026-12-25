# Adaptive inference-time compute for a small language model

**In short.** On 250 held-out synthetic arithmetic questions, Qwen2.5-0.5B-Instruct was tested with four ways of
using its samples. Adaptive sampling used 34–39% fewer generated tokens than fixed majority voting over 4 samples
(B), and it was not less accurate. Strategy C1 chose exactly the same answer as B on all 250 questions, which
its rules guarantee (section 4.4). It used 34.3% fewer tokens. Strategy C2 used 38.7% fewer tokens and got
3 more questions right than B (+1.2 points, 95% CI 0.0 to +2.8). The difference comes entirely from 3 tied
votes, so this sample cannot show that C2 is more accurate than B. Majority voting was 4.4 points more accurate
than one greedy answer (95% CI 0.0 to +9.2; the lower end was −0.4 with another bootstrap seed), at about four
times the tokens. Part of that gap comes from how
answers were read, not from wrong arithmetic. On 3 questions the greedy output gave the correct answer and then kept
writing an invented new problem. Under a lenient reading chosen after the results were seen, A would have 196
correct and the gap would be 3.2 points (section 4.2). The main weakness of agreement-based stopping showed up
clearly: on 12 of the 179 questions where the first two samples agreed, they agreed on the same wrong answer.

All numbers in this report come from files in `outputs/test/` (n = 250 questions) unless another file is named.

## 1. Research question

Can an adaptive inference strategy reach accuracy comparable to fixed-budget majority voting while generating
fewer tokens?

The adaptive strategies decide without reference answers. They either return an answer after the first two
samples, or draw more samples when those first answers disagree or are invalid. The model weights stay frozen;
there is no training, verifier, reward model or oracle.

## 2. Methodology

### 2.1 Strategies

| Strategy | Rule | Outputs used |
|---|---|---|
| A: greedy | Answer of the greedy output (sample index 0) | 1 |
| B: fixed majority | Majority vote over sampled outputs 1–4 | 4 |
| C1: strict agreement | If samples 1 and 2 are both valid and identical, return that answer. Otherwise add samples 3 and 4 and take the majority vote over 1–4 | 2 or 4 |
| C2: early majority | If samples 1 and 2 are both valid and identical, return that answer. Otherwise add sample 3; if any valid answer has 2 votes, return it. Otherwise add sample 4 and take the majority vote over 1–4 | 2, 3 or 4 |

Voting rules for B, C1 and C2:
- Only valid answers vote, and the answer with the most votes wins.
- Ties go to the answer that appeared first in sample order.
- If no output is valid, the strategy returns `failure`, which counts as incorrect.

C1 and C2 were fully defined before any data was seen and were not tuned.

### 2.2 Shared sample pool (paired design)

For each question the model generated one pool of 5 outputs:
- sample index 0: greedy decoding;
- sample indices 1–4: random sampling, each with its own seed derived from `(base_seed, question_id, sample_index)`
  by a SHA-256 hash.

Every strategy reads from this same pool. B, C1 and C2 take sampled outputs strictly in the order 1, 2, 3, 4.
A strategy is charged tokens and latency only for the outputs it actually used. Its latency for a question is the
sum of the measured latencies of those outputs.

This is a paired design with common random numbers. B, C1 and C2 draw from the same 4 random samples, and A uses
the same greedy output whatever the other strategies do. So differences between strategies come from their rules,
not from different random samples. The results still depend on which samples happened to be drawn. For example, the
3 tied votes behind the C2 − B difference (section 4.4) are themselves a matter of chance.

### 2.3 Answer parsing and correctness

- **Prompt format.** The prompt asks for short working and a last line `Final answer: <integer>`.
- **Parser.** A deterministic parser reads the integer directly after the last `Final answer:` marker. It
  tolerates letter case, markdown bold, whitespace, thousands commas, a leading `+`, forms like `42.0`, and the
  Unicode minus sign.
- **Invalid outputs.** An output is invalid if:
  - there is no marker followed by a whole integer;
  - the number is followed by an operator or a second number (for example `3 + 4 = 7`);
  - or the output was truncated (it hit the token limit without an end-of-sequence token).

  The specification says truncated outputs count as incorrect and must be reported separately. Treating them as
  invalid, so that they also do not vote, was this project's own design choice. Its effect is measured in
  section 4.2.
- **Numbers elsewhere in the text are ignored.** A number that appears anywhere else in the text never counts.

Correctness is computed in a separate step, after all selections are final. That step compares the selected
answer with the reference answer.

### 2.4 Keeping labels away from selection

Strategy functions receive only the question text and a pool of `Candidate` objects. A `Candidate` holds only model
output fields: parsed answer, validity, stop reason, token count and latency. It has no field for reference answers,
correctness, split or category, and the pool rejects any other type.

The tests check the following:
- the function signatures;
- that the strategies module never imports the data or evaluation code;
- that running the full selection, evaluation and metrics pipeline with deliberately wrong reference answers gives
  a byte-identical `selections.jsonl`.

### 2.5 Metrics and statistics

Metrics follow the specification:
- accuracy (correct / n);
- total, mean and median generated tokens and latency per question;
- average number of generations per question;
- truncation, invalid and failure rates.

Truncation and invalid rates are shares of the outputs each strategy actually used. Because truncated outputs
count as invalid, the invalid rate includes truncations. The separate parse-failure rate (invalid but not
truncated) was 0 for every strategy.

Comparisons:
- **Accuracy differences** (C1 − B, C2 − B, B − A) come with paired bootstrap 95% confidence intervals: 10,000
  resamples of the 250 questions, seed 0, percentile method.
- **Relative token savings** = 1 − (adaptive tokens / B tokens).
- **Token efficiency** = correct answers / total generated tokens. This is a secondary metric only.

Token counts are the actual generated token IDs, including the final end-of-sequence token. No claim of
statistical significance is made.

## 3. Experimental setup

**Hardware** (`outputs/environment.json`):
- GPU: NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB (6141 MiB), driver 610.88.
- CPU: AMD Ryzen 7 7840HS (`cpu_name` in `outputs/environment.json`).
- RAM: 15.3 GB.
- OS: Windows 11 (build 26200).

**Software** (`requirements.txt`): Python 3.11.9, PyTorch 2.11.0+cu128, Transformers 5.19.0, run in a project
virtual environment.

**Model:**
- `Qwen/Qwen2.5-0.5B-Instruct`, loaded once in FP16 on the GPU with its chat template.
- Loading took 3.0 s for the test run (`outputs/test/run.log`).
- Peak GPU memory allocated by PyTorch was 970 MB (`outputs/test/run.log`).

**Decoding:**

| Setting | Greedy (index 0) | Sampled (indices 1–4) |
|---|---|---|
| do_sample | False | True |
| temperature | not used | 0.7 |
| top_p | not used | 0.9 |
| top_k | disabled | disabled |
| repetition_penalty | 1.0 | 1.0 |
| max_new_tokens | 96 | 96 |
| batch size | 1 | 1 |

Qwen's own `generation_config.json` sets `top_k=20`, `top_p=0.8` and `repetition_penalty=1.1`. Transformers 5.19
fills any setting not passed explicitly from that file. So `top_k=0` and `repetition_penalty=1.0` were passed
explicitly, so that decoding matches the specification. The settings actually used were checked on the loaded
model, and they are also checked by a unit test that replays Transformers' own merge. Both end-of-sequence tokens
(`<|im_end|>` 151645 and `<|endoftext|>` 151643) count as stops.

**Prompt** (`configs/final.yaml`, identical for all strategies):
- A system line, then an instruction to write "Working:", a few short plain-text calculation lines, and a last line
  `Final answer: <integer>`.
- One worked example ("Sam has 15 apples and buys 4 bags with 6 apples in each bag…"). It is not in the dataset.

The first prompt wording failed badly on validation questions. On 5 questions, 22 of 25 outputs hit the 96-token
limit, because the model wrote long LaTeX explanations. The wording was revised four times on validation questions
only, judging only format: truncation, invalid answers, and whether working was shown. Accuracy was not used to
choose. `max_new_tokens` was never changed. The history is in `outputs/phase4_check/NOTES.md`.

**Dataset** (`data/`, generated by `src/data/generate_dataset.py`, seed 20261009):
- 300 unique questions with integer answers computed exactly by Python.
- Four balanced categories:
  - addition/subtraction of three 3-digit numbers;
  - multiplication of a 2-digit number by a number from 3 to 19;
  - expressions with parentheses;
  - two-step word problems from 9 templates.
- Split: 50 validation questions (13/13/12/12 per category) and 250 test questions (62/62/63/63). The splits are
  disjoint, and tests check counts, disjointness and every reference answer.

**Validation run and freeze** (`outputs/validation/summary.json`, n = 50 questions):
- Greedy accuracy was 39/50 (78%), inside the 20–90% band, so difficulty was not changed.
- The highest invalid and truncation rates were both 2%, below the 10% and 5% limits.
- Generation took 209 s for 50 questions, so the full test run fitted easily into the time budget.

The configuration was then frozen in `configs/final.yaml` and committed (commit `cab0e97`) before the test set was
evaluated. Nothing was changed after test results were seen.

## 4. Results (test set, n = 250 questions)

### 4.1 Main table

| Strategy | Correct / n | Accuracy | Tokens: total / mean / median | Latency per question: mean / median | Total latency | Generations per question | Truncation rate | Invalid rate | Failure rate |
|---|---|---|---|---|---|---|---|---|---|
| A | 193 / 250 | 77.2% | 8,419 / 33.7 / 32.0 | 853 / 827 ms | 213 s | 1.00 | 0.8% (2/250) | 0.8% (2/250) | 0.8% (2) |
| B | 204 / 250 | 81.6% | 33,928 / 135.7 / 132.0 | 3,478 / 3,364 ms | 869 s | 4.00 | 1.1% (11/1000) | 1.1% (11/1000) | 0.0% |
| C1 | 204 / 250 | 81.6% | 22,286 / 89.1 / 74.0 | 2,284 / 1,890 ms | 571 s | 2.57 | 1.2% (8/642) | 1.2% (8/642) | 0.0% |
| C2 | 207 / 250 | 82.8% | 20,789 / 83.2 / 73.5 | 2,131 / 1,890 ms | 533 s | 2.42 | 1.2% (7/604) | 1.2% (7/604) | 0.0% |

Every invalid output was a truncated output; the parse-failure rate was 0 for all strategies.

Token efficiency (correct answers per 1,000 generated tokens, a secondary metric):
- A: 22.9
- B: 6.0
- C1: 9.2
- C2: 10.0

### 4.2 Comparisons (paired bootstrap, 10,000 resamples, n = 250)

| Comparison | Accuracy difference | 95% CI | Relative token savings vs. B | Questions where only the first strategy is right / only the second is right |
|---|---|---|---|---|
| C1 − B | 0.0 points | 0.0 to 0.0 | 34.3% | 0 / 0 |
| C2 − B | +1.2 points | 0.0 to +2.8 | 38.7% | 3 / 0 |
| B − A | +4.4 points | 0.0 to +9.2 | (B uses 4.0× A's tokens) | 23 / 12 |

The discordant counts are in `outputs/test/error_analysis_counts.json`.

How to read the intervals:
- **B − A:** the interval reaches 0. The independent checker, using a different bootstrap seed, got a lower bound of
  −0.4 points (`outputs/test/verification/comparison.md`). So this sample cannot rule out no difference between B
  and A.
- **C2 − B:** the lower bound cannot fall below 0, because no question was right under B and wrong under C2 (3 vs. 0
  discordant questions). With only 3 discordant questions, a bootstrap interval is a rough guide at best.
- **C1 − B:** the interval is exactly [0, 0] because C1 and B never differ (section 4.4).

**Post-hoc sensitivity to the answer-reading rules** (`outputs/test/posthoc_parser_sensitivity.json`, written after
the test results were seen; the frozen results above are the primary results).

Sometimes the model wrote a `Final answer:` line and then went on to invent a new problem. That caused two kinds of
loss:
- The invented problem had its own `Final answer:` line, and the parser takes the last one. This happened in 6
  outputs that ended normally; the first answer was correct in all 6.
- The output ran into the 96-token limit and was therefore invalid. All 13 truncated outputs had a first final
  answer before the cut, and 10 of those first answers were correct.

The analysis re-scored every strategy using the first `Final answer:` and accepting truncated outputs that contain
one. Samples, strategy rules and token counts were unchanged.
- **A:** goes from 193 to 196 correct (q0029, q0131, q0264).
- **B, C1 and C2:** their correct counts do not change (204, 204, 207).
- **C1 and C2 token savings vs. B** rise slightly, to 35.8% and 39.9%:
  - both stop after 2 samples on 4 more questions (q0073, q0131, q0188, q0264);
  - C2 also stops at sample 3 instead of 4 on q0025.

Under this reading, B − A would be +3.2 points instead of +4.4. These rules penalise A more than the voting
strategies, because one lost output decides A's whole answer, while a vote can absorb it.

### 4.3 Adaptive stopping (C1 and C2)

| | C1 | C2 |
|---|---|---|
| Stopped after 2 samples | 179 / 250 (71.6%) | 179 / 250 (71.6%) |
| Needed additional samples | 71 / 250 (28.4%) | 71 / 250 (28.4%); 38 stopped at 3, 33 used 4 |
| Accuracy when stopped early | 167 / 179 (93.3%) | 167 / 179 (93.3%) |
| Accuracy when more samples were needed | 37 / 71 (52.1%) | 40 / 71 (56.3%) |

Disagreement between the first two samples was a useful warning sign. When they agreed, the answer was right 93% of
the time. When they did not, the final answer was right only about half the time, even after more samples.

### 4.4 Why C1 equals B, and why C2 differs from B on only 3 questions

These two results follow from the rules, and the raw logs confirm them.

**C1 can never choose a different answer from B.**
- If samples 1 and 2 agree on an answer x, x already has 2 of the 4 votes.
- Any other answer can at most tie with 2 votes, and the tie-break then picks x because it appeared first.
- If samples 1 and 2 do not agree, C1 simply runs B's vote.

C1 selected B's answer on 250/250 test questions. A unit test checks this for every agreement pattern of 4
outputs (4 distinct answers plus "invalid", all 625 combinations). So C1's equal accuracy is guaranteed by design,
not discovered by the experiment. What the experiment measured is how much C1 saves: the first two samples agreed
on 71.6% of questions, which gave the 34.3% token saving.

**C2 can differ from B only in one tie pattern**: samples 1–4 read a, b, b, a. In that case:
- C2 stops at sample 3 with b.
- B sees a 2–2 tie, and the tie-break picks a.

This happened on 3 test questions (q0054, q0113, q0178). The answer b was correct each time. The +1.2-point
difference is therefore 3 questions decided by the tie-break rule. It does not show that C2 reasons better, and the
confidence interval includes 0.

### 4.5 Sample budget (optional plot 4)

Majority vote over only the first k sampled outputs:

| k | Correct | Accuracy | Mean tokens per question |
|---|---|---|---|
| 1 | 185 / 250 | 74.0% | 33.9 |
| 2 | 187 / 250 | 74.8% | 67.7 |
| 4 | 204 / 250 | 81.6% | 135.7 |

A single sampled output (T = 0.7) was less accurate than the greedy output: 185 vs. 193 correct out of 250 (no
interval computed). Voting over 2
samples adds little, because with 2 disagreeing samples the tie-break just picks sample 1.

### 4.6 Accuracy by category

| Category (n) | A | B | C1 | C2 |
|---|---|---|---|---|
| add/sub (62) | 40 (64.5%) | 37 (59.7%) | 37 (59.7%) | 38 (61.3%) |
| multiplication (62) | 61 (98.4%) | 59 (95.2%) | 59 (95.2%) | 59 (95.2%) |
| parentheses (63) | 50 (79.4%) | 60 (95.2%) | 60 (95.2%) | 60 (95.2%) |
| word problem (63) | 42 (66.7%) | 48 (76.2%) | 48 (76.2%) | 50 (79.4%) |

The gain from voting over greedy came from parentheses expressions and word problems. On add/sub and
multiplication, greedy was slightly ahead. These per-category groups have only about 62 questions each, so the
differences are uncertain.

### 4.7 Plots (`outputs/test/plots/`)

1. `accuracy_vs_tokens.png`: accuracy against total generated tokens, one point per strategy. The y-axis starts
   at 76%, not 0, so that the points can be told apart.
2. `token_distribution.png`: histograms of tokens charged per question. C1 and C2 have a large peak at the low
   end (questions that stopped after 2 samples) and a long tail of questions that needed 3 or 4 samples.
3. `accuracy_by_category.png`: accuracy by category and strategy.
4. `accuracy_vs_budget.png`: majority vote over the first k = 1, 2, 4 samples, with greedy as a reference line.
   The points are not joined by a line, because k = 3 was not measured.

No plot shows error bars; see the intervals in section 4.2.

![Accuracy vs tokens](outputs/test/plots/accuracy_vs_tokens.png)
![Token distribution](outputs/test/plots/token_distribution.png)
![Accuracy by category](outputs/test/plots/accuracy_by_category.png)
![Accuracy vs budget](outputs/test/plots/accuracy_vs_budget.png)

### 4.8 Runtime

- **Test run:** generating 1,250 outputs (250 questions × 5) took 1,086 s (18.1 min), about 4.3 s per question
  (`outputs/test/run.log`).
- **Validation run:** 209 s.
- **Whole project:** about 1 h 12 min of real time, from the first environment check (15:45:54 local time, the
  first `nvidia-smi` call) to the final checks (about 16:58). That covers setup, coding, review, all model runs,
  analysis, verification and this report, and is well under the 4-hour target. Git commit times record each
  phase.

Latencies are for sequential batch-size-1 generation. See limitation 6.

## 5. Error analysis

`outputs/test/error_analysis.jsonl` lists one row per (failure type, question). Each row has the question,
reference answer, all 5 candidate answers, the selected answer of every strategy, the number of generations and the
tokens. Counts are in `error_analysis_counts.json`.

| Failure type | Count (questions or outputs) |
|---|---|
| A wrong, but C1 or C2 right | 25 questions |
| All four strategies wrong | 32 questions (add/sub 18, word problems 11, parentheses 2, multiplication 1) |
| C1 / C2 used extra samples and still ended wrong | 34 / 31 questions |
| C1 / C2 stopped early on two identical wrong answers | 12 / 12 questions (the same 12) |
| B picked a wrong answer that had at least 2 votes | 30 questions |
| All 4 samples identical, valid and wrong | 4 of the 150 questions with 4 identical answers |
| Truncated outputs | 13 outputs (all word problems) |
| Outputs with two `Final answer:` lines (model continued with an invented problem) | 12 outputs (6 ended normally, 6 truncated) |
| Parse failures (not truncated) | 0 outputs |

### Representative failures

1. **Confidently wrong early stop (q0006, add/sub).** "What is 702 + 652 − 325?" The reference answer is 1029.
   - The greedy output said 1029, which is correct.
   - All 4 sampled outputs said 1039. Three wrote the single line `702 + 652 - 325 = 1039`; one wrote
     `702 + 652 = 1354` and then `1354 - 325 = 1039`.
   - C1 and C2 stopped after 2 samples (62 tokens) with the wrong answer. B used 135 tokens to reach the same wrong
     answer.

   Agreement measured how consistent the model was, not whether it was right. This is the central limitation:
   4 of the 12 wrong early stops were questions that greedy decoding got right.
2. **Shared wrong plan (q0045, word problem).** "A library had 332 books. It received 130 new books and then lent
   out 253 books. How many books are in the library now?" The reference answer is 209.
   - Four of the five outputs (greedy and samples 1–3) wrote a first line with an arithmetic slip
     (`332 + 130 - 253 = 219`, or 119 in one sample), then wrote `332 - 253 = 79` and answered 79. That last step
     ignores the 130 new books.
   - Sample 4 answered 209, which is correct, but C1 and C2 had already stopped after samples 1 and 2, and B's vote
     was 3 to 1 against it.

   When the model's errors are systematic, more samples of the same model do not fix them.
3. **Correct greedy, consistent sampling error (q0049, multiplication).** "What is 13 * 93?" The reference answer
   is 1209.
   - Greedy said 1209.
   - Samples 1–3 said 1199 and sample 4 said 1209.
   - C1 and C2 stopped at 2 samples with 1199, and B also chose 1199 by 3 votes to 1.

   This kind of case is part of why B, C1 and C2 were slightly below A on multiplication (59 vs. 61 of 62). It is
   consistent with sampling at temperature 0.7 producing arithmetic slips that greedy decoding avoids, but a
   2-question difference is too small to be sure.
4. **Extra samples without gain (q0004, word problem).** "A bus has 50 passengers. At the first stop, 36 passengers
   get off and 34 passengers get on. How many passengers are on the bus now?" The reference answer is 48.
   - Sample 1 answered 86 and sample 2 answered 52, so C1 and C2 drew samples 3 and 4.
   - Both said 88 (`50 - 36 + 34 = 38`, then `50 + 38 = 88`), so every strategy returned 88.

   The adaptive rule spent 134 tokens and still ended wrong. Disagreement correctly signalled a hard question, but
   the extra samples could not repair it.
5. **Misread problem plus truncation (q0025, word problem).** "Each ticket costs 6 dollars. A group buys 6 tickets
   and pays with 111 dollars. How many dollars of change does the group get?" The reference answer is 75.
   - Every output multiplied 6 × 111.
   - Sample 2 wrote `Final answer: -555` and then started "Example 2: The perimeter of a rectangle…" until it hit
     96 tokens. It was counted as truncated and invalid.
   - All strategies answered −555.
6. **Correct answer, then an invented problem (q0029, q0131, q0264, greedy output).** In each case the greedy
   output wrote the correct `Final answer:` line and then went on to invent a new problem ("Problem: A recipe calls
   for…", "Problem: A farmer has 30 chickens…").
   - In q0029 and q0131 this ran into the 96-token limit. Truncated outputs count as incorrect.
   - In q0264 the invented problem ended with its own `Final answer: 25`. The parser takes the last marker, so it
     read 25 instead of the correct 3.

   A lost all three questions this way. Across all outputs:
   - all 13 truncated outputs contained a first final answer before the cut, and 10 of those were correct;
   - 10 outputs that ended normally still had text after their first final-answer line; 6 of them had a second
     marker, and in all 6 the first answer was correct (`error_analysis_counts.json`,
     `posthoc_parser_sensitivity.json`).

   A possible cause, not tested here, is that the worked example in the prompt invites the model to keep writing new
   "problems" and "examples".
7. **Where sampling and voting helped, and C1/C2 saved tokens (q0009, add/sub).** "What is 612 − 330 + 993?" The reference answer is 1275.
   - Greedy wrote `612 - 330 + 993 = 393 + 993 = 1386`, getting the first step wrong.
   - Samples 1 and 2 both found 1275, so C1 and C2 stopped after 96 tokens with the right answer. B was also right
     but needed 156 tokens. The adaptive rule did not change the answer here; it only saved tokens.

## 6. Limitations

1. **Agreement on wrong answers.** Agreement between samples is only a proxy for confidence: the model can repeat the
   same mistake. 12 of the 179 early stops (6.7%) were two identical wrong answers, and in 4 of these the greedy
   answer was right. All four samples were identical and wrong on 4 questions. No agreement-based rule can catch
   these cases.
2. **Small sample size.** n = 250 test questions; about 62 per category. The confidence intervals are wide; the
   B − A interval reaches 0. The C2 − B difference rests on 3 questions. No result here is claimed to be
   statistically significant.
3. **Results that follow from the rules.**
   - C1's equal accuracy to B is guaranteed by the tie-break rule (section 4.4), so this experiment measures C1's
     token savings, not its accuracy.
   - C2's small edge comes from a tie-break difference. A different tie-break rule, such as a random one, would give
     different numbers.
4. **Synthetic arithmetic only.** The questions come from simple templates with small numbers. The results may not
   transfer to natural math word problems (such as GSM8K) or other tasks.
5. **One small model.** Only Qwen2.5-0.5B-Instruct was tested, with one prompt, one temperature (0.7) and one
   maximum budget (4 samples).
6. **Latency measurement.** Latency is the sum of sequential batch-size-1 generations on one laptop GPU. A system
   that generated B's 4 samples in one batch could have a lower wall-clock time for B. So the latency figures show
   compute spent, not the best possible response time.
7. **Answer-reading rules and the "invented follow-up problem" behaviour.**
   - All 13 truncations, and 10 outputs that ended normally, came from the model writing a final answer and then
     continuing, usually by inventing a new problem. The worked example in the prompt may encourage this, but that
     was not tested.
   - Two of this project's own design choices turned this behaviour into lost answers:
     - Truncated outputs were treated as invalid, so they do not vote. The specification only requires that they
       count as incorrect.
     - The parser takes the last `Final answer:` marker, so in 6 outputs it read the invented problem's answer. The
       specification does not say which marker to use.

     The Phase 3 code review raised both choices, and both were kept.
   - Together these rules cost A 3 correct answers. They made C1 draw extra samples on 4 questions and C2 on 5. They
     did not change any final answer of B, C1 or C2 (section 4.2, post-hoc analysis).
   - The pattern was already visible before the configuration was frozen. In the 50-question validation run, 3 of 250
     outputs (q0037 sample 4, q0215 samples 0 and 1) were truncated after a final answer followed by an invented
     "Problem: …". They were within the spec's 5% truncation limit and were not acted on. A first-marker rule, or a
     stop sequence after the final-answer line, would probably be better and should be decided before any future
     test run.
8. **Prompt development on validation data.** The prompt wording was revised on validation questions (format
   criteria only). This was allowed by the plan but is still a choice made by looking at model outputs.
9. **Reproducibility.** Sampled outputs use fixed seeds. On this machine, regenerating 4 test questions (20 outputs)
   in a new process gave identical text and token counts for 20/20 outputs
   (`outputs/test/reproducibility_check.json`). Outputs are not guaranteed to be bitwise identical on other GPUs,
   drivers or library versions.
10. **Process issue.** The test run crashed after all generations had been written. The cause was a bug in recording
    the config path in `run_info.json`. The bug was fixed and the run was resumed with `--resume`, which generated
    nothing new. As a result `outputs/test/run_info.json` has no session record; load time, wall time and peak
    memory for the test run are taken from `outputs/test/run.log`.

## 7. Future experiments

- Repeat the comparison on a natural-language benchmark such as GSM8K, and on larger models (for example
  Qwen2.5-1.5B or a Granite model), to see whether the 93% early-stop accuracy holds.
- Use more seeds or more questions so that the confidence intervals for C2 − B and B − A become informative.
- Compare tie-break rules (earliest, random, lowest-latency) to measure how much of C2's edge depends on them.
- Try larger maximum budgets (8 or 16 samples) with the same early-stopping rules, to see whether disagreement on
  hard questions can be resolved with more samples.
- Change the prompt so the model does not keep going after its final answer (for example, a stop string after the
  final-answer line), then re-measure truncation.
- Measure wall-clock latency with batched generation, so that B's parallel sampling is compared fairly.

## 8. Reproducibility and process

- **How to reproduce.** Exact commands are in `README.md`. Each phase was committed to git; `configs/final.yaml` was
  committed before the first test evaluation.
- **Independent code review.** A reviewer with fresh context checked the code against the specification before any
  model run (Phase 3).
  - It confirmed the strategy logic, label isolation, token counting, decoding settings and seeding.
  - It found 3 minor bugs (mock-output guard, `--resume` consistency, a partly written last log line), 1 wrong code
    comment and 3 gaps in the tests. It raised 2 judgment calls about reading answers, and noted that the
    error-analysis and plotting scripts were not written yet.
  - The bugs, the comment and the test gaps were fixed, and the two scripts were added.
  - For the judgment calls, several parser edge cases were fixed, but the two rules discussed in limitation 7 were
    kept: truncated outputs do not vote, and the parser takes the last marker.
  - The resolution list is in the Phase 3 commit message.
- **Independent verification.** After the analysis, a separate checker recomputed the metrics from the raw JSONL logs
  with its own script, which does not import the project's metrics code (Phase 8):
  - its own re-implementation of the parser disagreed with the logged answers on 0 of 1,250 outputs;
  - all 172 values it compared matched `summary.json`, apart from float rounding in one sum.

  Its script and comparison are in `outputs/test/verification/`. The checker also pointed out the last-marker issue
  described in limitation 7.
- **Runtime.** About 1 h 12 min in total (section 4.8).
- **Tests.** The full pytest suite passes (93 tests); the final run is saved in `outputs/pytest_final.txt`.
- **Warning in the logs.** Transformers prints "generation flags are not valid and may be ignored: ['top_k']" for
  greedy calls. This is expected: `top_k=0` is passed to switch off Qwen's default top-k, and it has no effect in
  greedy mode. The settings actually used were checked on the loaded model (section 3).
