"""POST-HOC sensitivity analysis (not part of the frozen, pre-registered analysis).

Some outputs give a correct "Final answer:" and then continue by inventing a new
problem, which either (a) has its own "Final answer:" line, so the frozen
last-marker rule picks the invented answer, or (b) runs into max_new_tokens, so
the output is truncated and invalid. This script re-scores every strategy with a
lenient rule: use the FIRST "Final answer: <integer>" in the text and accept it
even if the output was later truncated. Strategy rules, samples and token counts
are unchanged. Written after the test results were seen; reported only as a
sensitivity check.

Run from the project root: .venv/Scripts/python.exe outputs/test/posthoc_parser_sensitivity.py
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.inference.strategies import STRATEGIES, Candidate, apply_strategy  # noqa: E402

FIRST = re.compile(r"final\s+answer\s*(?:\*\*)?\s*:\s*(?:\*\*)?\s*([+-]?\d[\d,]*)(?![\d.,]*\d)", re.I)

gens = [json.loads(l) for l in open(ROOT / "outputs/test/generations.jsonl", encoding="utf-8")]
data = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / "data/test.jsonl", encoding="utf-8")}
frozen = defaultdict(dict)
for l in open(ROOT / "outputs/test/evaluations.jsonl", encoding="utf-8"):
    r = json.loads(l)
    frozen[r["strategy"]][r["question_id"]] = r

by_q = defaultdict(list)
changed_outputs = []
for g in gens:
    m = FIRST.search(g["raw_output"])
    ans = int(m.group(1).replace(",", "")) if m else None
    old = g["parsed_answer"] if g["is_valid"] else None
    if ans != old:
        changed_outputs.append({"question_id": g["question_id"], "sample_index": g["sample_index"],
                                "stop_reason": g["stop_reason"], "frozen_answer": old, "lenient_answer": ans,
                                "reference_answer": data[g["question_id"]]["reference_answer"]})
    by_q[g["question_id"]].append(Candidate(g["sample_index"], ans, ans is not None, g["stop_reason"],
                                            g["completion_tokens"], g["latency_ms"]))

result = {"note": "POST-HOC sensitivity analysis; the frozen primary results are in summary.json.",
          "n_questions": len(by_q), "outputs_whose_answer_changes": changed_outputs, "strategies": {}}
for s in STRATEGIES:
    correct = tokens = 0
    flips = {"wrong_to_right": [], "right_to_wrong": []}
    for qid, cands in sorted(by_q.items()):
        res = apply_strategy(s, data[qid]["question"], cands)
        ok = res.selected_answer is not None and res.selected_answer == data[qid]["reference_answer"]
        correct += ok
        tokens += res.tokens_charged
        was = frozen[s][qid]["correct"]
        if ok and not was:
            flips["wrong_to_right"].append(qid)
        if was and not ok:
            flips["right_to_wrong"].append(qid)
    result["strategies"][s] = {"correct": correct, "accuracy": correct / len(by_q), "tokens_total": tokens,
                               "frozen_correct": sum(r["correct"] for r in frozen[s].values()),
                               "frozen_tokens_total": sum(r["tokens_charged"] for r in frozen[s].values()), **flips}

out = ROOT / "outputs/test/posthoc_parser_sensitivity.json"
out.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps({k: {kk: v[kk] for kk in ("frozen_correct", "correct", "frozen_tokens_total", "tokens_total",
                                             "wrong_to_right", "right_to_wrong")}
                  for k, v in result["strategies"].items()}, indent=1))
print("outputs whose answer changes:", len(changed_outputs))
