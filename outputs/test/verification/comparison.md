# Independent metric verification: test split

Recomputed by `outputs/test/verification/recompute_metrics.py` from `outputs/test/generations.jsonl` (raw_output re-parsed independently) and `data/test.jsonl`; no project code imported. Compared against `outputs/test/summary.json`.

- Rows compared: 172; point-estimate mismatches: **0**
- Raw-output parse disagreements with logged parsed_answer/is_valid: **0** of 1250
- Bootstrap: 10000 paired resamples over questions, numpy default_rng seed 777, percentile CI (project uses seed 0; CI agreement is not required).

| metric | project value | my value | match |
|---|---|---|---|
| A.n | 250 | 250 | yes |
| A.correct | 193 | 193 | yes |
| A.accuracy | 0.772 | 0.772 | yes |
| A.tokens_total | 8419 | 8419 | yes |
| A.tokens_mean | 33.676 | 33.676 | yes |
| A.tokens_median | 32.0 | 32.0 | yes |
| A.latency_total_ms | 213183.2500000001 | 213183.2500000001 | yes |
| A.latency_mean_ms | 852.733 | 852.733 | yes |
| A.latency_median_ms | 826.6225 | 826.6225 | yes |
| A.avg_generations | 1.0 | 1.0 | yes |
| A.outputs_used | 250 | 250 | yes |
| A.truncated_outputs | 2 | 2 | yes |
| A.truncation_rate | 0.008 | 0.008 | yes |
| A.invalid_outputs | 2 | 2 | yes |
| A.invalid_rate | 0.008 | 0.008 | yes |
| A.parse_failure_outputs (invalid, not truncated) | 0 | 0 | yes |
| A.parse_failure_rate | 0.0 | 0.0 | yes |
| A.failures | 2 | 2 | yes |
| A.failure_rate | 0.008 | 0.008 | yes |
| A.token_efficiency_correct_per_token | 0.022924337807340538 | 0.022924337807340538 | yes |
| B.n | 250 | 250 | yes |
| B.correct | 204 | 204 | yes |
| B.accuracy | 0.816 | 0.816 | yes |
| B.tokens_total | 33928 | 33928 | yes |
| B.tokens_mean | 135.712 | 135.712 | yes |
| B.tokens_median | 132.0 | 132.0 | yes |
| B.latency_total_ms | 869457.3609999992 | 869457.3609999993 | yes |
| B.latency_mean_ms | 3477.829444 | 3477.829444 | yes |
| B.latency_median_ms | 3363.5035 | 3363.5035 | yes |
| B.avg_generations | 4.0 | 4.0 | yes |
| B.outputs_used | 1000 | 1000 | yes |
| B.truncated_outputs | 11 | 11 | yes |
| B.truncation_rate | 0.011 | 0.011 | yes |
| B.invalid_outputs | 11 | 11 | yes |
| B.invalid_rate | 0.011 | 0.011 | yes |
| B.parse_failure_outputs (invalid, not truncated) | 0 | 0 | yes |
| B.parse_failure_rate | 0.0 | 0.0 | yes |
| B.failures | 0 | 0 | yes |
| B.failure_rate | 0.0 | 0.0 | yes |
| B.token_efficiency_correct_per_token | 0.00601273284602688 | 0.00601273284602688 | yes |
| C1.n | 250 | 250 | yes |
| C1.correct | 204 | 204 | yes |
| C1.accuracy | 0.816 | 0.816 | yes |
| C1.tokens_total | 22286 | 22286 | yes |
| C1.tokens_mean | 89.144 | 89.144 | yes |
| C1.tokens_median | 74.0 | 74.0 | yes |
| C1.latency_total_ms | 570877.0180000002 | 570877.0180000002 | yes |
| C1.latency_mean_ms | 2283.508072 | 2283.5080719999996 | yes |
| C1.latency_median_ms | 1889.9185 | 1889.9185 | yes |
| C1.avg_generations | 2.568 | 2.568 | yes |
| C1.outputs_used | 642 | 642 | yes |
| C1.truncated_outputs | 8 | 8 | yes |
| C1.truncation_rate | 0.012461059190031152 | 0.012461059190031152 | yes |
| C1.invalid_outputs | 8 | 8 | yes |
| C1.invalid_rate | 0.012461059190031152 | 0.012461059190031152 | yes |
| C1.parse_failure_outputs (invalid, not truncated) | 0 | 0 | yes |
| C1.parse_failure_rate | 0.0 | 0.0 | yes |
| C1.failures | 0 | 0 | yes |
| C1.failure_rate | 0.0 | 0.0 | yes |
| C1.token_efficiency_correct_per_token | 0.00915372879834874 | 0.00915372879834874 | yes |
| C1.n_stopped_early | 179 | 179 | yes |
| C1.n_additional | 71 | 71 | yes |
| C1.frac_additional | 0.284 | 0.284 | yes |
| C1.correct_stopped_early | 167 | 167 | yes |
| C1.accuracy_stopped_early | 0.9329608938547486 | 0.9329608938547486 | yes |
| C1.correct_additional | 37 | 37 | yes |
| C1.accuracy_additional | 0.5211267605633803 | 0.5211267605633803 | yes |
| C1.generations_histogram[2] | 179 | 179 | yes |
| C1.generations_histogram[3] | 0 | 0 | yes |
| C1.generations_histogram[4] | 71 | 71 | yes |
| C2.n | 250 | 250 | yes |
| C2.correct | 207 | 207 | yes |
| C2.accuracy | 0.828 | 0.828 | yes |
| C2.tokens_total | 20789 | 20789 | yes |
| C2.tokens_mean | 83.156 | 83.156 | yes |
| C2.tokens_median | 73.5 | 73.5 | yes |
| C2.latency_total_ms | 532769.8000000002 | 532769.8000000002 | yes |
| C2.latency_mean_ms | 2131.0792 | 2131.0792 | yes |
| C2.latency_median_ms | 1889.9185 | 1889.9185 | yes |
| C2.avg_generations | 2.416 | 2.416 | yes |
| C2.outputs_used | 604 | 604 | yes |
| C2.truncated_outputs | 7 | 7 | yes |
| C2.truncation_rate | 0.011589403973509934 | 0.011589403973509934 | yes |
| C2.invalid_outputs | 7 | 7 | yes |
| C2.invalid_rate | 0.011589403973509934 | 0.011589403973509934 | yes |
| C2.parse_failure_outputs (invalid, not truncated) | 0 | 0 | yes |
| C2.parse_failure_rate | 0.0 | 0.0 | yes |
| C2.failures | 0 | 0 | yes |
| C2.failure_rate | 0.0 | 0.0 | yes |
| C2.token_efficiency_correct_per_token | 0.009957188897974891 | 0.009957188897974891 | yes |
| C2.n_stopped_early | 179 | 179 | yes |
| C2.n_additional | 71 | 71 | yes |
| C2.frac_additional | 0.284 | 0.284 | yes |
| C2.correct_stopped_early | 167 | 167 | yes |
| C2.accuracy_stopped_early | 0.9329608938547486 | 0.9329608938547486 | yes |
| C2.correct_additional | 40 | 40 | yes |
| C2.accuracy_additional | 0.5633802816901409 | 0.5633802816901409 | yes |
| C2.generations_histogram[2] | 179 | 179 | yes |
| C2.generations_histogram[3] | 38 | 38 | yes |
| C2.generations_histogram[4] | 33 | 33 | yes |
| C1-B.accuracy_diff_pp | 0.0 | 0.0 | yes |
| C1-B.relative_token_savings | 0.3431384107521811 | 0.3431384107521811 | yes |
| C1-B.ci95_pp (bootstrap; seed differs) | [0.00, 0.00] (seed 0) | [0.00, 0.00] (seed 777) | yes |
| C2-B.accuracy_diff_pp | 1.2 | 1.2 | yes |
| C2-B.relative_token_savings | 0.38726125913699594 | 0.38726125913699594 | yes |
| C2-B.ci95_pp (bootstrap; seed differs) | [0.00, 2.80] (seed 0) | [0.00, 2.80] (seed 777) | yes |
| B-A.accuracy_diff_pp | 4.3999999999999995 | 4.3999999999999995 | yes |
| B-A.ci95_pp (bootstrap; seed differs) | [0.00, 9.20] (seed 0) | [0.00, 9.20] (seed 777) | yes |
| A.by_category.add_sub.correct | 40 | 40 | yes |
| A.by_category.add_sub.n | 62 | 62 | yes |
| A.by_category.add_sub.accuracy | 0.6451612903225806 | 0.6451612903225806 | yes |
| A.by_category.multiplication.correct | 61 | 61 | yes |
| A.by_category.multiplication.n | 62 | 62 | yes |
| A.by_category.multiplication.accuracy | 0.9838709677419355 | 0.9838709677419355 | yes |
| A.by_category.parentheses.correct | 50 | 50 | yes |
| A.by_category.parentheses.n | 63 | 63 | yes |
| A.by_category.parentheses.accuracy | 0.7936507936507936 | 0.7936507936507936 | yes |
| A.by_category.word_problem.correct | 42 | 42 | yes |
| A.by_category.word_problem.n | 63 | 63 | yes |
| A.by_category.word_problem.accuracy | 0.6666666666666666 | 0.6666666666666666 | yes |
| B.by_category.add_sub.correct | 37 | 37 | yes |
| B.by_category.add_sub.n | 62 | 62 | yes |
| B.by_category.add_sub.accuracy | 0.5967741935483871 | 0.5967741935483871 | yes |
| B.by_category.multiplication.correct | 59 | 59 | yes |
| B.by_category.multiplication.n | 62 | 62 | yes |
| B.by_category.multiplication.accuracy | 0.9516129032258065 | 0.9516129032258065 | yes |
| B.by_category.parentheses.correct | 60 | 60 | yes |
| B.by_category.parentheses.n | 63 | 63 | yes |
| B.by_category.parentheses.accuracy | 0.9523809523809523 | 0.9523809523809523 | yes |
| B.by_category.word_problem.correct | 48 | 48 | yes |
| B.by_category.word_problem.n | 63 | 63 | yes |
| B.by_category.word_problem.accuracy | 0.7619047619047619 | 0.7619047619047619 | yes |
| C1.by_category.add_sub.correct | 37 | 37 | yes |
| C1.by_category.add_sub.n | 62 | 62 | yes |
| C1.by_category.add_sub.accuracy | 0.5967741935483871 | 0.5967741935483871 | yes |
| C1.by_category.multiplication.correct | 59 | 59 | yes |
| C1.by_category.multiplication.n | 62 | 62 | yes |
| C1.by_category.multiplication.accuracy | 0.9516129032258065 | 0.9516129032258065 | yes |
| C1.by_category.parentheses.correct | 60 | 60 | yes |
| C1.by_category.parentheses.n | 63 | 63 | yes |
| C1.by_category.parentheses.accuracy | 0.9523809523809523 | 0.9523809523809523 | yes |
| C1.by_category.word_problem.correct | 48 | 48 | yes |
| C1.by_category.word_problem.n | 63 | 63 | yes |
| C1.by_category.word_problem.accuracy | 0.7619047619047619 | 0.7619047619047619 | yes |
| C2.by_category.add_sub.correct | 38 | 38 | yes |
| C2.by_category.add_sub.n | 62 | 62 | yes |
| C2.by_category.add_sub.accuracy | 0.6129032258064516 | 0.6129032258064516 | yes |
| C2.by_category.multiplication.correct | 59 | 59 | yes |
| C2.by_category.multiplication.n | 62 | 62 | yes |
| C2.by_category.multiplication.accuracy | 0.9516129032258065 | 0.9516129032258065 | yes |
| C2.by_category.parentheses.correct | 60 | 60 | yes |
| C2.by_category.parentheses.n | 63 | 63 | yes |
| C2.by_category.parentheses.accuracy | 0.9523809523809523 | 0.9523809523809523 | yes |
| C2.by_category.word_problem.correct | 50 | 50 | yes |
| C2.by_category.word_problem.n | 63 | 63 | yes |
| C2.by_category.word_problem.accuracy | 0.7936507936507936 | 0.7936507936507936 | yes |
| majority_first_k[1].correct | 185 | 185 | yes |
| majority_first_k[1].accuracy | 0.74 | 0.74 | yes |
| majority_first_k[1].tokens_total | 8471 | 8471 | yes |
| majority_first_k[1].tokens_mean | 33.884 | 33.884 | yes |
| majority_first_k[1].n | 250 | 250 | yes |
| majority_first_k[2].correct | 187 | 187 | yes |
| majority_first_k[2].accuracy | 0.748 | 0.748 | yes |
| majority_first_k[2].tokens_total | 16927 | 16927 | yes |
| majority_first_k[2].tokens_mean | 67.708 | 67.708 | yes |
| majority_first_k[2].n | 250 | 250 | yes |
| majority_first_k[4].correct | 204 | 204 | yes |
| majority_first_k[4].accuracy | 0.816 | 0.816 | yes |
| majority_first_k[4].tokens_total | 33928 | 33928 | yes |
| majority_first_k[4].tokens_mean | 135.712 | 135.712 | yes |
| majority_first_k[4].n | 250 | 250 | yes |
| n_questions | 250 | 250 | yes |

## Notes

1. All point estimates match exactly (or within float rounding: B latency_total differs only in the last float digit due to summation order). Parse disagreements: 0 of 1250 (13 truncated outputs are invalid in both; logged parsed_answer equals my raw parse for all 1250, including truncated ones).
2. C1 selects the same answer as B on every question, and this follows from the rules. If samples 1 and 2 agree on answer x, then in a 4-sample vote x has at least 2 votes, and any 2-2 tie is broken toward x because x appears first. So C1 - B = 0.0 pp, with CI [0, 0], is guaranteed by construction and is not an empirical finding. C1's saving of 34.3% in tokens comes at no accuracy cost.
3. The B - A lower CI bound sits at the edge of zero. Seeds 0, 2, 3, 42 and 777 give [0.0, ~9.2], and seed 1 gives [-0.4, 9.2]. Do not describe B - A as significant (spec: n = 250, no significance claims).
4. Parser convention (last "Final answer:" marker, as specified): some outputs continue with a made-up follow-up problem that has its own "Final answer:". The last marker then carries the follow-up's answer (e.g. q0264 sample 0: 3 then 25; q0073 samples 2 and 3; q0131 samples 1 and 4). This matches the spec and the project. It changes Strategy A on q0264 (selects 25, reference 3). Worth mentioning in error analysis.
5. For C2, "stopped early" here means stopped after 2 samples, which matches the project. Another definition, stopped before 4 samples (n = 217), gives early-stop accuracy 0.912 and all-4 accuracy 0.273 (9/33).
