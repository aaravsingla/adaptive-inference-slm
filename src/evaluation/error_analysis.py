"""Error analysis (spec section 10).

Reads evaluations.jsonl, generations.jsonl and the dataset, and writes
<output-dir>/error_analysis.jsonl with one row per (error type, question).
Error types:
  a_wrong_adaptive_right    A is wrong but C1 or C2 is right
  all_wrong                 every strategy is wrong
  extra_samples_no_gain     C1 or C2 drew extra samples and still ended wrong
  early_stop_wrong_agreement C1/C2 stopped early on two identical wrong answers
  majority_wrong_agreement  B selected a wrong answer that had >= 2 votes
  parse_failure             an output with no valid final answer (not truncated)
  truncated                 an output that hit max_new_tokens
Reference answers appear here (evaluation output), never in strategy inputs.

Usage: python -m src.evaluation.error_analysis --split test
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.run_evaluation import check_models
from src.utils.logging import PROJECT_ROOT, read_jsonl, write_json, write_jsonl

STRATS = ("A", "B", "C1", "C2")


def _candidates(gens_q: dict[int, dict]) -> dict[str, object]:
    return {str(i): (g["parsed_answer"] if g["is_valid"] else ("truncated" if g["stop_reason"] == "length"
                                                                 else "invalid"))
            for i, g in sorted(gens_q.items())}


def build_error_analysis(evaluations: list[dict], generations: list[dict], dataset: list[dict]) -> list[dict]:
    ds = {d["id"]: d for d in dataset}
    ev = defaultdict(dict)
    for r in evaluations:
        ev[r["question_id"]][r["strategy"]] = r
    gens = defaultdict(dict)
    for g in generations:
        gens[g["question_id"]][g["sample_index"]] = g

    def base(qid: str, etype: str, focus: str | None = None) -> dict:
        d = ds[qid]
        return {
            "type": etype,
            "focus_strategy": focus,
            "question_id": qid,
            "category": d["category"],
            "question": d["question"],
            "reference_answer": d["reference_answer"],
            "candidate_answers": _candidates(gens[qid]),  # by sample index; 0 = greedy
            "selected_answer": {s: ev[qid][s]["selected_answer"] for s in STRATS if s in ev[qid]},
            "correct": {s: ev[qid][s]["correct"] for s in STRATS if s in ev[qid]},
            "num_generations": {s: ev[qid][s]["num_generations"] for s in STRATS if s in ev[qid]},
            "tokens": {s: ev[qid][s]["tokens_charged"] for s in STRATS if s in ev[qid]},
        }

    rows = []
    for qid in sorted(ev):
        e = ev[qid]
        if not e["A"]["correct"] and (e["C1"]["correct"] or e["C2"]["correct"]):
            rows.append(base(qid, "a_wrong_adaptive_right"))
        if not any(e[s]["correct"] for s in STRATS):
            rows.append(base(qid, "all_wrong"))
        for s in ("C1", "C2"):
            r = e[s]
            if not r["stopped_early"] and not r["correct"]:
                rows.append(base(qid, "extra_samples_no_gain", s))
            if r["stopped_early"] and not r["correct"]:
                rows.append(base(qid, "early_stop_wrong_agreement", s))
        b = e["B"]
        if not b["correct"] and b["selected_answer"] != "failure":
            votes = sum(1 for a, v in zip(b["candidate_answers"], b["used_valid"])
                        if v and a == b["selected_answer"])
            if votes >= 2:
                row = base(qid, "majority_wrong_agreement", "B")
                row["wrong_answer_votes"] = votes
                rows.append(row)
        for i, g in sorted(gens[qid].items()):
            if g["stop_reason"] == "length" or g["parsed_answer"] is None:
                etype = "truncated" if g["stop_reason"] == "length" else "parse_failure"
                row = base(qid, etype)
                row.update({"sample_index": i, "stop_reason": g["stop_reason"],
                            "completion_tokens": g["completion_tokens"], "raw_output": g["raw_output"]})
                rows.append(row)
    return rows


def supporting_counts(evaluations: list[dict], generations: list[dict], dataset: list[dict]) -> dict:
    """Descriptive counts quoted in the report (discordant pairs, agreement patterns, truncation)."""
    ref = {d["id"]: d["reference_answer"] for d in dataset}
    ev = defaultdict(dict)
    for r in evaluations:
        ev[r["question_id"]][r["strategy"]] = r
    out = {"discordant_pairs": {}}
    for x, y in (("C1", "B"), ("C2", "B"), ("B", "A"), ("C1", "A"), ("C2", "A")):
        out["discordant_pairs"][f"{x}_right_{y}_wrong"] = sum(e[x]["correct"] and not e[y]["correct"] for e in ev.values())
        out["discordant_pairs"][f"{y}_right_{x}_wrong"] = sum(e[y]["correct"] and not e[x]["correct"] for e in ev.values())
    out["c1_same_selection_as_b"] = sum(e["C1"]["selected_answer"] == e["B"]["selected_answer"] for e in ev.values())
    out["c2_differs_from_b"] = [
        {"question_id": q, "sampled_answers_1_to_4": e["B"]["candidate_answers"], "B": e["B"]["selected_answer"],
         "C2": e["C2"]["selected_answer"], "reference_answer": ref[q]}
        for q, e in sorted(ev.items()) if e["C2"]["selected_answer"] != e["B"]["selected_answer"]]
    b = [e["B"] for e in ev.values()]
    unanimous = [r for r in b if all(r["used_valid"]) and len(set(r["candidate_answers"])) == 1]
    out["b_all_four_samples_identical"] = len(unanimous)
    out["b_all_four_samples_identical_and_wrong"] = sum(not r["correct"] for r in unanimous)
    early_wrong = [e for e in ev.values() if e["C1"]["stopped_early"] and not e["C1"]["correct"]]
    out["c1_early_stop_wrong_where_greedy_correct"] = sum(e["A"]["correct"] for e in early_wrong)
    def continues_after_answer(text: str) -> bool:
        lines = text.splitlines()
        first = next((i for i, ln in enumerate(lines) if "final answer" in ln.lower()), None)
        return first is not None and any(ln.strip() for ln in lines[first + 1:])

    eos = [g for g in generations if g["stop_reason"] == "eos"]
    out["eos_outputs_with_text_after_first_final_answer_line"] = sum(continues_after_answer(g["raw_output"])
                                                                     for g in eos)
    out["eos_outputs_with_two_final_answer_markers"] = sum(g["raw_output"].lower().count("final answer") >= 2
                                                           for g in eos)
    trunc = [g for g in generations if g["stop_reason"] == "length"]
    out["truncated_outputs"] = len(trunc)
    out["truncated_by_category"] = dict(Counter(next(d["category"] for d in dataset if d["id"] == g["question_id"])
                                                for g in trunc))
    out["all_wrong_by_category"] = dict(Counter(ev_q["A"]["category"] for ev_q in ev.values()
                                                if not any(ev_q[s]["correct"] for s in STRATS)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], default="test")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    out = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / args.split
    evaluations = read_jsonl(out / "evaluations.jsonl")
    qids = {r["question_id"] for r in evaluations}
    generations = [g for g in read_jsonl(out / "generations.jsonl") if g["question_id"] in qids]
    check_models(out, generations)
    dataset = read_jsonl(PROJECT_ROOT / "data" / f"{args.split}.jsonl")
    rows = build_error_analysis(evaluations, generations, dataset)
    write_jsonl(out / "error_analysis.jsonl", rows)
    counts = Counter((r["type"], r["focus_strategy"]) for r in rows)
    summary = {f"{t}" + (f"[{s}]" if s else ""): n for (t, s), n in sorted(counts.items(), key=str)}
    summary["n_questions"] = len(qids)
    summary["supporting_counts"] = supporting_counts(evaluations, generations, dataset)
    write_json(out / "error_analysis_counts.json", summary)
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
