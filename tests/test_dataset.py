"""Dataset: counts, disjoint splits, correct references (spec section 4)."""
import re
from collections import Counter
from pathlib import Path

import pytest

from src.data.generate_dataset import CATEGORIES, build_items, public_fields
from src.utils.logging import PROJECT_ROOT, load_config, read_jsonl

CFG = load_config()
SEED = CFG["dataset"]["generation_seed"]
DATA = PROJECT_ROOT / "data"
FIELDS = {"id", "question", "reference_answer", "category", "split", "generation_seed"}


@pytest.fixture(scope="module")
def files():
    val, test = read_jsonl(DATA / "validation.jsonl"), read_jsonl(DATA / "test.jsonl")
    assert val and test, "run `python -m src.data.generate_dataset` first"
    return val, test


def test_counts(files):
    val, test = files
    assert len(val) == 50 and len(test) == 250


def test_fields_and_split_labels(files):
    val, test = files
    for r in val + test:
        assert set(r) == FIELDS and isinstance(r["reference_answer"], int)
    assert {r["split"] for r in val} == {"validation"} and {r["split"] for r in test} == {"test"}


def test_disjoint_and_no_duplicate_questions(files):
    val, test = files
    assert not {r["id"] for r in val} & {r["id"] for r in test}
    texts = [r["question"] for r in val + test]
    assert len(texts) == len(set(texts)) == 300
    assert len({r["id"] for r in val + test}) == 300


def test_categories_balanced(files):
    for rows in files:
        counts = Counter(r["category"] for r in rows)
        assert set(counts) == set(CATEGORIES)
        assert max(counts.values()) - min(counts.values()) <= 1


def test_files_match_fixed_seed_generation(files):
    val, test = files
    regenerated = sorted((public_fields(r) for r in build_items(SEED)), key=lambda r: r["id"])
    assert regenerated == sorted(val + test, key=lambda r: r["id"])


def test_reference_answers_correct():
    """Recompute every reference answer independently of the stored value."""
    for item in build_items(SEED):
        q, ans = item["question"], item["reference_answer"]
        assert ans >= 0
        if item["category"] in ("add_sub", "multiplication", "parentheses"):
            m = re.fullmatch(r"What is ([0-9+\-*() ]+)\?", q)
            assert m, q
            assert eval(m.group(1), {"__builtins__": {}}) == ans, q
        else:
            # The stored expression must use exactly the numbers stated in the question
            # ("twice" contributes the 2), and evaluate to the reference answer.
            expr = item["expression"]
            q_nums = Counter(re.findall(r"\d+", q))
            if "twice" in q:
                q_nums["2"] += 1
                q_nums.update(re.findall(r"\d+", q)[:1])  # the base amount is used twice
            assert Counter(re.findall(r"\d+", expr)) == q_nums, (q, expr)
            assert eval(expr, {"__builtins__": {}}) == ans


def test_word_problem_answers_spot_check():
    """Hand-verified templates: solve from the text with template-specific rules."""
    for item in build_items(SEED):
        if item["category"] != "word_problem":
            continue
        q = item["question"]
        n = [int(x) for x in re.findall(r"\d+", q)]
        if "bags with" in q:
            assert item["reference_answer"] == n[0] + n[1] * n[2]
        elif "gives away" in q or "are broken" in q or "spends" in q or "are sold" in q:
            assert item["reference_answer"] == n[0] * n[1] - n[2]
        elif "lent out" in q:
            assert item["reference_answer"] == n[0] + n[1] - n[2]
        elif "twice as many" in q:
            assert item["reference_answer"] == 3 * n[0]
        elif "get off" in q:
            assert item["reference_answer"] == n[0] - n[1] + n[2]
        elif "change" in q:
            assert item["reference_answer"] == n[2] - n[0] * n[1]
        else:
            pytest.fail(f"unknown template: {q}")
