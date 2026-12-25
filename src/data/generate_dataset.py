"""Generate the synthetic arithmetic dataset (spec section 4).

300 questions in four balanced categories, split into 50 validation and
250 test questions. Reference answers are computed exactly with Python
integer arithmetic. Every question has a non-negative integer answer.

Usage:
    python -m src.data.generate_dataset [--seed N] [--out-dir data]
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from src.utils.logging import PROJECT_ROOT, load_config, write_jsonl

CATEGORIES = ["add_sub", "multiplication", "word_problem", "parentheses"]
PER_CATEGORY = 75  # 4 x 75 = 300

# Difficulty ranges. Phase 5 allows adjusting these once, if greedy
# validation accuracy is below 20% or above 90%.
RANGES = {
    "add_sub_operand": (100, 999),
    "add_sub_terms": (3, 3),
    "mul_left": (12, 99),
    "mul_right": (3, 19),
    "paren_small": (2, 20),
    "paren_large": (10, 60),
}

NAMES = ["Asha", "Ben", "Chen", "Dina", "Eli", "Farah", "Gabe", "Hana", "Ivan", "Jia",
         "Kofi", "Lena", "Mateo", "Nora", "Omar", "Priya", "Quinn", "Rosa", "Sami", "Tara"]


def _gen_add_sub(rng: random.Random) -> tuple[str, int, str]:
    lo, hi = RANGES["add_sub_operand"]
    n_terms = rng.randint(*RANGES["add_sub_terms"])
    while True:
        nums = [rng.randint(lo, hi) for _ in range(n_terms)]
        ops = [rng.choice(["+", "-"]) for _ in range(n_terms - 1)]
        expr = str(nums[0])
        for op, n in zip(ops, nums[1:]):
            expr += f" {op} {n}"
        value = _safe_eval(expr)
        if value >= 0:
            return f"What is {expr}?", value, expr


def _gen_multiplication(rng: random.Random) -> tuple[str, int, str]:
    a = rng.randint(*RANGES["mul_left"])
    b = rng.randint(*RANGES["mul_right"])
    if rng.random() < 0.5:
        a, b = b, a
    expr = f"{a} * {b}"
    return f"What is {expr}?", a * b, expr


def _gen_parentheses(rng: random.Random) -> tuple[str, int, str]:
    s = lambda: rng.randint(*RANGES["paren_small"])
    L = lambda: rng.randint(*RANGES["paren_large"])
    forms = [
        lambda: f"({L()} + {L()}) * {s()}",
        lambda: f"{s()} * ({L()} - {s()})",
        lambda: f"({L()} - {s()}) * ({s()} + {s()})",
        lambda: f"({L()} + {L()}) * {s()} - {L()}",
        lambda: f"{L()} + {s()} * ({s()} + {s()})",
        lambda: f"({s()} * {s()}) - ({L()} - {L()})",
        lambda: f"{L()} - ({s()} + {s()}) * 2",
    ]
    while True:
        expr = rng.choice(forms)()
        value = _safe_eval(expr)
        if value >= 0:
            return f"What is {expr}?", value, expr


def _gen_word_problem(rng: random.Random) -> tuple[str, int, str]:
    """Two-step word problems. Returns (question, answer, expression)."""
    name = rng.choice(NAMES)
    r = rng.randint
    t = rng.randrange(9)
    if t == 0:
        a, b, c = r(5, 40), r(2, 9), r(3, 12)
        q = (f"{name} has {a} marbles. {name} buys {b} bags with {c} marbles in each bag. "
             f"How many marbles does {name} have now?")
        expr = f"{a} + {b} * {c}"
    elif t == 1:
        a, b = r(6, 24), r(3, 12)
        c = r(1, a * b - 1)
        q = (f"A box holds {a} pencils. A teacher buys {b} boxes and gives away {c} pencils. "
             f"How many pencils does the teacher have left?")
        expr = f"{a} * {b} - {c}"
    elif t == 2:
        a, b = r(12, 60), r(3, 9)
        c = r(1, a * b - 1)
        q = (f"{name} earns {a} dollars per day for {b} days and then spends {c} dollars. "
             f"How many dollars does {name} have left?")
        expr = f"{a} * {b} - {c}"
    elif t == 3:
        a, b = r(100, 500), r(20, 150)
        c = r(10, a + b - 1)
        q = (f"A library had {a} books. It received {b} new books and then lent out {c} books. "
             f"How many books are in the library now?")
        expr = f"{a} + {b} - {c}"
    elif t == 4:
        a, b = r(4, 20), r(5, 25)
        c = r(1, a * b - 1)
        q = (f"A hall has {a} rows of chairs with {b} chairs in each row. {c} chairs are broken. "
             f"How many chairs are not broken?")
        expr = f"{a} * {b} - {c}"
    elif t == 5:
        a, b = r(8, 30), r(3, 14)
        c = r(1, a * b - 1)
        q = (f"A farm collects {a} eggs each day for {b} days. Then {c} eggs are sold. "
             f"How many eggs are left?")
        expr = f"{a} * {b} - {c}"
    elif t == 6:
        a = r(12, 90)
        q = (f"{name} reads {a} pages on Monday and twice as many pages on Tuesday. "
             f"How many pages does {name} read in total on the two days?")
        expr = f"{a} + 2 * {a}"
    elif t == 7:
        a = r(20, 70)
        b = r(1, a - 1)
        c = r(1, 40)
        q = (f"A bus has {a} passengers. At the first stop, {b} passengers get off and {c} passengers get on. "
             f"How many passengers are on the bus now?")
        expr = f"{a} - {b} + {c}"
    else:
        a, b = r(3, 25), r(2, 9)
        c = a * b + r(1, 100)
        q = (f"Each ticket costs {a} dollars. A group buys {b} tickets and pays with {c} dollars. "
             f"How many dollars of change does the group get?")
        expr = f"{c} - {a} * {b}"
    return q, _safe_eval(expr), expr


GENERATORS = {
    "add_sub": _gen_add_sub,
    "multiplication": _gen_multiplication,
    "word_problem": _gen_word_problem,
    "parentheses": _gen_parentheses,
}


def _safe_eval(expr: str) -> int:
    """Evaluate an integer expression containing only digits, + - * ( ) and spaces."""
    allowed = set("0123456789+-*() ")
    if not set(expr) <= allowed:
        raise ValueError(f"Unexpected characters in expression: {expr!r}")
    value = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - input restricted above
    if not isinstance(value, int):
        raise ValueError(f"Non-integer result for {expr!r}")
    return value


def build_items(seed: int, n_validation: int = 50, n_test: int = 250) -> list[dict]:
    """Return all items (with an internal `expression` field used only by tests)."""
    assert n_validation + n_test == PER_CATEGORY * len(CATEGORIES)
    rng = random.Random(seed)
    seen: set[str] = set()
    per_cat: dict[str, list[tuple[str, int, str]]] = {}
    for cat in CATEGORIES:
        items = []
        while len(items) < PER_CATEGORY:
            q, ans, expr = GENERATORS[cat](rng)
            if q in seen:
                continue
            seen.add(q)
            items.append((q, ans, expr))
        per_cat[cat] = items

    # Balanced split: distribute validation slots across categories as evenly as possible.
    base, extra = divmod(n_validation, len(CATEGORIES))
    val_counts = {cat: base + (1 if i < extra else 0) for i, cat in enumerate(CATEGORIES)}

    records = []
    for cat in CATEGORIES:
        for k, (q, ans, expr) in enumerate(per_cat[cat]):
            split = "validation" if k < val_counts[cat] else "test"
            records.append({"question": q, "reference_answer": ans, "category": cat,
                            "split": split, "expression": expr})
    rng.shuffle(records)
    for i, rec in enumerate(records):
        rec["id"] = f"q{i + 1:04d}"
        rec["generation_seed"] = seed
    return records


def public_fields(rec: dict) -> dict:
    keys = ["id", "question", "reference_answer", "category", "split", "generation_seed"]
    return {k: rec[k] for k in keys}


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=cfg["dataset"]["generation_seed"])
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT / "data"))
    args = ap.parse_args()
    records = build_items(args.seed, cfg["dataset"]["n_validation"], cfg["dataset"]["n_test"])
    out = Path(args.out_dir)
    for split in ["validation", "test"]:
        rows = sorted((public_fields(r) for r in records if r["split"] == split), key=lambda r: r["id"])
        write_jsonl(out / f"{split}.jsonl", rows)
        counts = {c: sum(r["category"] == c for r in rows) for c in CATEGORIES}
        print(f"{split}: {len(rows)} questions {counts}")


if __name__ == "__main__":
    main()
