# Phase 4 check: real model on validation questions (prompt development)

All runs used validation questions only (q0002, q0005, q0016, q0032, q0035, ...), the real
Qwen2.5-0.5B-Instruct model, and max_new_tokens = 96 (never changed). Prompt wordings were judged on
format only: truncation, invalid answers, and whether working was shown. Accuracy was not used to choose.

Model load: 3.2-4.6 s; 950 MB allocated after load; peak about 969 MB during generation.
Effective decoding (checked on the loaded model): index 0 GREEDY_SEARCH with repetition_penalty 1.0;
indices 1-4 SAMPLE with temperature 0.7, top_p 0.9, top_k disabled (0), repetition_penalty 1.0.
EOS ids: 151643 <|endoftext|>, 151645 <|im_end|>.

| Prompt | Questions x outputs | Truncated | Invalid | Outputs without working | Mean tokens | Files |
|---|---|---|---|---|---|---|
| v1 (original default.yaml) | 5 x 5 = 25 | 22 | 25 | n/a | 94.2 | prompt_v1/ |
| v2 (short, no LaTeX) | 10 x 3 = 30 | 2 | 10 | n/a | 18.5 | not kept (console only) |
| v3 (one-shot, no working shown in example) | 10 x 3 = 30 | 0 | 3 | most | 11.0 | not kept (console only) |
| v4 (working first, example) | 10 x 3 = 30 | 0 | 0 | 16 | 23.9 | prompt_variants_v4_v5.yaml |
| v5 ("Working:" label, example) | 10 x 3 = 30 | 0 | 0 | 0 | 35.1 | prompt_variants_v4_v5.yaml |

v1 failure: long LaTeX explanations or \boxed{} answers, cut off at 96 tokens before any final-answer line.
v3/v4 failure: the model often skipped the working and wrote only "Final answer: N" (spec asks for brief working).
v5 chosen. Full pipeline re-run with v5 on 5 validation questions: prompt_v5/ (0 truncated, 0 invalid; parser
agreed with an independent last-line check on 25/25 outputs).
