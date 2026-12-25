"""Metrics and paired bootstrap (spec section 8)."""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.utils.logging import write_json

COMPARISONS = [("C1", "B"), ("C2", "B"), ("B", "A")]
BUDGETS = (1, 2, 4)


def paired_bootstrap_ci(x: Sequence[float], y: Sequence[float], n_resamples: int = 10_000,
                        seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of (x - y) over questions with a percentile bootstrap CI (resampling questions)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    assert x.shape == y.shape and x.ndim == 1 and len(x) > 0
    d = x - y
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_resamples, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(d.mean()), float(lo), float(hi)


def _rate(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def _strategy_metrics(rows: list[dict]) -> dict:
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    tokens = [r["tokens_charged"] for r in rows]
    lat = [r["latency_charged_ms"] for r in rows]
    outputs_used = sum(r["num_generations"] for r in rows)
    truncated = sum(sr == "length" for r in rows for sr in r["used_stop_reasons"])
    invalid = sum(not v for r in rows for v in r["used_valid"])
    # Invalid outputs that were NOT truncated: formatting/parse failures only.
    parse_fail = sum((not v) and sr != "length" for r in rows
                     for v, sr in zip(r["used_valid"], r["used_stop_reasons"]))
    failures = sum(r["selected_answer"] == "failure" for r in rows)
    m = {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "tokens_total": int(sum(tokens)),
        "tokens_mean": statistics.fmean(tokens),
        "tokens_median": float(statistics.median(tokens)),
        "latency_total_ms": float(sum(lat)),
        "latency_mean_ms": statistics.fmean(lat),
        "latency_median_ms": float(statistics.median(lat)),
        "avg_generations": outputs_used / n,
        "outputs_used": outputs_used,
        "truncated_outputs": truncated,
        "truncation_rate": _rate(truncated, outputs_used),
        "invalid_outputs": invalid,
        "invalid_rate": _rate(invalid, outputs_used),
        "parse_failure_outputs": parse_fail,
        "parse_failure_rate": _rate(parse_fail, outputs_used),
        "failures": failures,
        "failure_rate": failures / n,
        "token_efficiency_correct_per_token": correct / sum(tokens) if sum(tokens) else None,
    }
    if rows[0]["strategy"] in ("C1", "C2"):
        early = [r for r in rows if r["stopped_early"]]
        extra = [r for r in rows if not r["stopped_early"]]
        m.update({
            "n_stopped_early": len(early),
            "n_additional": len(extra),
            "frac_additional": len(extra) / n,
            "correct_stopped_early": sum(r["correct"] for r in early),
            "accuracy_stopped_early": _rate(sum(r["correct"] for r in early), len(early)),
            "correct_additional": sum(r["correct"] for r in extra),
            "accuracy_additional": _rate(sum(r["correct"] for r in extra), len(extra)),
            "generations_histogram": {str(k): sum(r["num_generations"] == k for r in rows) for k in (2, 3, 4)},
        })
    return m


def _budget_curve(evaluations: list[dict], generation_rows: list[dict]) -> dict:
    """Optional plot 4: majority vote over the first k sampled outputs (k = 1, 2, 4)."""
    from src.inference.strategies import Candidate, majority_vote

    refs = {r["question_id"]: r["reference_answer"] for r in evaluations}
    by_q = defaultdict(dict)
    for g in generation_rows:
        by_q[g["question_id"]][g["sample_index"]] = Candidate.from_generation_row(g)
    curve = {}
    for k in BUDGETS:
        correct, tokens = 0, 0
        for qid, ref in refs.items():
            cands = [by_q[qid][i] for i in range(1, k + 1)]
            ans = majority_vote(cands)
            correct += ans is not None and ans == ref
            tokens += sum(c.completion_tokens for c in cands)
        n = len(refs)
        curve[str(k)] = {"k": k, "n": n, "correct": correct, "accuracy": correct / n,
                         "tokens_total": tokens, "tokens_mean": tokens / n}
    return curve


def compute_summary(evaluations: Sequence[dict], generation_rows: Sequence[dict], split: str,
                    strategies: Sequence[str], cfg: Optional[dict] = None) -> dict:
    models = sorted({g["model"] for g in generation_rows})
    ev_cfg = (cfg or {}).get("evaluation", {})
    n_res = int(ev_cfg.get("bootstrap_resamples", 10_000))
    b_seed = int(ev_cfg.get("bootstrap_seed", 0))

    by_s: dict[str, list[dict]] = defaultdict(list)
    for r in evaluations:
        by_s[r["strategy"]].append(r)
    for s in by_s:
        by_s[s].sort(key=lambda r: r["question_id"])
    per = {s: _strategy_metrics(by_s[s]) for s in strategies}

    comparisons = {}
    for x, y in COMPARISONS:
        if x in by_s and y in by_s:
            qx = [r["question_id"] for r in by_s[x]]
            assert qx == [r["question_id"] for r in by_s[y]], "paired comparison needs identical questions"
            diff, lo, hi = paired_bootstrap_ci([r["correct"] for r in by_s[x]], [r["correct"] for r in by_s[y]],
                                               n_resamples=n_res, seed=b_seed)
            comp = {"n": len(qx), "accuracy_diff_pp": 100 * diff, "ci95_low_pp": 100 * lo,
                    "ci95_high_pp": 100 * hi, "bootstrap_resamples": n_res, "bootstrap_seed": b_seed}
            if y == "B":
                comp["relative_token_savings"] = 1 - per[x]["tokens_total"] / per["B"]["tokens_total"]
            comparisons[f"{x}-{y}"] = comp

    categories = sorted({r["category"] for r in evaluations})
    by_category = {}
    for s in strategies:
        by_category[s] = {}
        for c in categories:
            rows = [r for r in by_s[s] if r["category"] == c]
            by_category[s][c] = {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                                 "accuracy": _rate(sum(r["correct"] for r in rows), len(rows))}

    summary = {
        "split": split,
        "n_questions": len({r["question_id"] for r in evaluations}),
        "models": models,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "strategies": per,
        "comparisons": comparisons,
        "by_category": by_category,
    }
    if "B" in strategies:
        summary["budget_curve"] = _budget_curve(by_s["B"], list(generation_rows))
    return summary


CSV_FIELDS = ["strategy", "n", "correct", "accuracy", "tokens_total", "tokens_mean", "tokens_median",
              "latency_total_ms", "latency_mean_ms", "latency_median_ms", "avg_generations",
              "truncation_rate", "invalid_rate", "parse_failure_rate", "failure_rate", "token_efficiency_correct_per_token",
              "frac_additional", "accuracy_stopped_early", "accuracy_additional",
              "comparison", "accuracy_diff_pp", "ci95_low_pp", "ci95_high_pp", "relative_token_savings_vs_B"]


def save_summary(summary: dict, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    write_json(output_dir / "summary.json", summary)
    with open(output_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for s, m in summary["strategies"].items():
            row = {k: m.get(k) for k in CSV_FIELDS}
            row["strategy"] = s
            # C1 and C2 are compared with B; B is compared with A.
            key = f"{s}-A" if s == "B" else f"{s}-B"
            comp = summary["comparisons"].get(key)
            if comp:
                row["comparison"] = key.replace("-", " - ")
                row["accuracy_diff_pp"] = comp["accuracy_diff_pp"]
                row["ci95_low_pp"] = comp["ci95_low_pp"]
                row["ci95_high_pp"] = comp["ci95_high_pp"]
                row["relative_token_savings_vs_B"] = comp.get("relative_token_savings")
            w.writerow(row)
