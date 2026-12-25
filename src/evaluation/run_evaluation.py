"""Selection and evaluation steps.

1. `run_selection` applies the strategies to the logged generations. It is
   given question texts only (no labels) and writes `selections.jsonl`.
2. `evaluate` joins the final selections with reference answers and writes
   `evaluations.jsonl`. This is the only place where reference answers meet
   strategy outputs, and it never modifies a selection.

CLI (re-runs selection, evaluation and metrics from saved logs, no GPU):
    python -m src.evaluation.run_evaluation --split test [--output-dir outputs/test]
"""
from __future__ import annotations

import argparse
import copy
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from src.inference.strategies import STRATEGIES, Candidate, apply_strategy, required_sample_indices
from src.utils.logging import PROJECT_ROOT, read_jsonl, write_jsonl

FAILURE = "failure"


def run_selection(generation_rows: Sequence[dict], question_texts: dict[str, str],
                  strategies: Sequence[str] = STRATEGIES) -> list[dict]:
    """Apply strategies to every question. Inputs contain no reference answers."""
    by_q: dict[str, list[Candidate]] = defaultdict(list)
    for row in generation_rows:
        by_q[row["question_id"]].append(Candidate.from_generation_row(row))
    needed = set(required_sample_indices(strategies))
    out = []
    for qid in sorted(by_q):
        cands = by_q[qid]
        have = {c.sample_index for c in cands}
        if not needed <= have:
            raise ValueError(f"Question {qid} is missing sample indices {sorted(needed - have)}")
        for s in strategies:
            res = asdict(apply_strategy(s, question_texts[qid], cands))
            if res["selected_answer"] is None:
                res["selected_answer"] = FAILURE
            out.append({"question_id": qid, **res})
    return out


def evaluate(selection_rows: Sequence[dict], dataset_rows: Sequence[dict]) -> list[dict]:
    """Join selections with references. Returns new rows; inputs are not modified."""
    refs = {r["id"]: r for r in dataset_rows}
    out = []
    for sel in selection_rows:
        ref = refs[sel["question_id"]]
        row = copy.deepcopy(dict(sel))
        row["reference_answer"] = ref["reference_answer"]
        row["category"] = ref["category"]
        row["correct"] = sel["selected_answer"] != FAILURE and sel["selected_answer"] == ref["reference_answer"]
        out.append(row)
    return out


def check_complete(selection_rows: Sequence[dict], question_ids: Sequence[str],
                   strategies: Sequence[str]) -> None:
    got = {(r["strategy"], r["question_id"]) for r in selection_rows}
    missing = [(s, q) for s in strategies for q in question_ids if (s, q) not in got]
    if missing:
        raise ValueError(f"{len(missing)} (strategy, question) pairs missing, e.g. {missing[:3]}")


REAL_RESULT_DIRS = ("validation", "test")


def check_models(output_dir: Path, generation_rows: Sequence[dict]) -> list[str]:
    """One model per output dir, and never mock outputs in the real result folders."""
    models = sorted({g["model"] for g in generation_rows})
    if len(models) > 1:
        raise RuntimeError(f"{output_dir} mixes outputs from several models: {models}")
    real_dirs = {(PROJECT_ROOT / "outputs" / d).resolve() for d in REAL_RESULT_DIRS}
    if "mock" in models and Path(output_dir).resolve() in real_dirs:
        raise RuntimeError(f"Mock-model outputs found in real result folder {output_dir}; refusing.")
    return models


def process_output_dir(split: str, output_dir: Path, strategies: Sequence[str] = STRATEGIES,
                       question_ids: Sequence[str] | None = None, cfg: dict | None = None,
                       dataset_path: Path | None = None) -> dict:
    """Selection -> evaluation -> metrics for one output directory."""
    from src.evaluation.metrics import compute_summary, save_summary

    output_dir = Path(output_dir)
    dataset = read_jsonl(dataset_path or PROJECT_ROOT / "data" / f"{split}.jsonl")
    gens = read_jsonl(output_dir / "generations.jsonl")
    check_models(output_dir, gens)  # before anything is written
    logged = sorted({g["question_id"] for g in gens})
    if question_ids is None:
        question_ids = logged
    dataset = [d for d in dataset if d["id"] in set(question_ids)]
    gens = [g for g in gens if g["question_id"] in set(question_ids)]
    texts = {d["id"]: d["question"] for d in dataset}  # question text only
    selections = run_selection(gens, texts, strategies)
    check_complete(selections, question_ids, strategies)
    write_jsonl(output_dir / "selections.jsonl", selections)
    evaluations = evaluate(selections, dataset)
    write_jsonl(output_dir / "evaluations.jsonl", evaluations)
    summary = compute_summary(evaluations, gens, split=split, strategies=strategies, cfg=cfg)
    save_summary(summary, output_dir)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "test"], required=True)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    args = ap.parse_args()
    out = Path(args.output_dir) if args.output_dir else PROJECT_ROOT / "outputs" / args.split
    summary = process_output_dir(args.split, out, args.strategies)
    for s in args.strategies:
        m = summary["strategies"][s]
        print(f"{s:>2}: {m['correct']}/{m['n']} acc={m['accuracy']:.3f} avg_tokens={m['tokens_mean']:.1f}")


if __name__ == "__main__":
    main()
