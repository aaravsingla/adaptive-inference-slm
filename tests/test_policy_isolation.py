"""Strategies cannot see labels, and labels cannot change selections."""
import ast
import copy
import dataclasses
import inspect
from pathlib import Path

import pytest

from src.evaluation.run_evaluation import evaluate, run_selection
from src.inference import strategies as S
from src.inference.generate import generate_pool_for_question, get_eos_token_ids
from src.models.mock_model import load_mock_model
from src.utils.logging import load_config

LABEL_WORDS = ("reference", "label", "correct", "split", "category", "gold", "target")


def test_strategy_signatures_take_only_question_and_pool():
    for name, fn in S.STRATEGY_FUNCS.items():
        params = list(inspect.signature(fn).parameters)
        assert params == ["question", "pool"], (name, params)
    assert list(inspect.signature(S.apply_strategy).parameters) == ["strategy", "question", "candidates"]


def test_candidate_has_no_label_fields():
    fields = {f.name for f in dataclasses.fields(S.Candidate)}
    assert fields == {"sample_index", "parsed_answer", "is_valid", "stop_reason", "completion_tokens",
                      "latency_ms"}
    for f in fields:
        assert not any(w in f for w in LABEL_WORDS)


def test_candidate_rejects_label_kwargs():
    with pytest.raises(TypeError):
        S.Candidate(sample_index=1, parsed_answer=3, is_valid=True, stop_reason="eos", completion_tokens=5,
                    latency_ms=1.0, reference_answer=3)


def test_candidate_from_row_drops_unknown_fields():
    row = {"question_id": "q1", "sample_index": 1, "parsed_answer": 3, "is_valid": True, "stop_reason": "eos",
           "completion_tokens": 5, "latency_ms": 1.0, "reference_answer": 99, "correct": True}
    c = S.Candidate.from_generation_row(row)
    assert not hasattr(c, "reference_answer") and not hasattr(c, "correct")


def test_pool_rejects_non_candidates():
    with pytest.raises(TypeError):
        S.SamplePool([{"sample_index": 0, "parsed_answer": 1, "reference_answer": 1}])


def test_strategies_module_does_not_import_data_or_evaluation():
    src = Path(S.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    assert not any(m.startswith(("src.data", "src.evaluation")) for m in imported), imported
    assert "reference_answer" not in src


def test_generation_log_has_no_labels():
    cfg = load_config()
    model, tok = load_mock_model()
    rows = generate_pool_for_question(model, tok, "q0001", "What is 2 + 3?", cfg, [0, 1, 2, 3, 4], 1234,
                                      get_eos_token_ids(model, tok), "mock")
    for r in rows:
        assert not any(w in k for k in r for w in ("reference", "correct", "label", "split", "category"))


def _mock_pool(n=12):
    cfg = load_config()
    model, tok = load_mock_model()
    eos = get_eos_token_ids(model, tok)
    dataset, gens = [], []
    for i in range(n):
        qid, q = f"q{i:04d}", f"What is {i} + {i * 3}?"
        dataset.append({"id": qid, "question": q, "reference_answer": i * 4, "category": "add_sub",
                        "split": "validation", "generation_seed": 0})
        gens += generate_pool_for_question(model, tok, qid, q, cfg, [0, 1, 2, 3, 4], 1234, eos, "mock")
    return dataset, gens


def test_poisoned_labels_do_not_change_selection():
    dataset, gens = _mock_pool()
    texts = {d["id"]: d["question"] for d in dataset}
    selections = run_selection(gens, texts)
    frozen = copy.deepcopy(selections)

    poisoned = [dict(d, reference_answer=-12345 - k) for k, d in enumerate(dataset)]
    flipped = []
    for k, d in enumerate(dataset):  # make every greedy/majority answer "correct"
        sel = next(s for s in selections if s["question_id"] == d["id"] and s["strategy"] == "B")
        flipped.append(dict(d, reference_answer=sel["selected_answer"]))

    ev_true = evaluate(selections, dataset)
    ev_poison = evaluate(selections, poisoned)
    ev_flip = evaluate(selections, flipped)

    assert selections == frozen  # evaluation did not mutate selections
    key = lambda r: (r["question_id"], r["strategy"])
    for a, b, c in zip(sorted(ev_true, key=key), sorted(ev_poison, key=key), sorted(ev_flip, key=key)):
        for f in ("selected_answer", "sample_indices_used", "tokens_charged", "num_generations", "stopped_early"):
            assert a[f] == b[f] == c[f]
    assert not any(r["correct"] for r in ev_poison)
    # Re-running selection is identical (selection never received labels at all).
    assert run_selection(gens, texts) == frozen


def test_selection_rows_contain_no_labels():
    dataset, gens = _mock_pool(4)
    sel = run_selection(gens, {d["id"]: d["question"] for d in dataset})
    for r in sel:
        assert "reference_answer" not in r and "correct" not in r and "category" not in r


def test_poisoned_labels_end_to_end_selections_identical(tmp_path):
    """Run the full selection -> evaluation -> metrics step with true and with
    poisoned reference answers: selections.jsonl must be byte-identical."""
    from src.evaluation.run_evaluation import process_output_dir
    from src.utils.logging import write_jsonl

    dataset, gens = _mock_pool(10)
    poisoned = [dict(d, reference_answer=d["reference_answer"] + 1000 + k) for k, d in enumerate(dataset)]
    write_jsonl(tmp_path / "true.jsonl", dataset)
    write_jsonl(tmp_path / "poisoned.jsonl", poisoned)
    outs = {}
    for name in ("true", "poisoned"):
        d = tmp_path / f"out_{name}"
        write_jsonl(d / "generations.jsonl", gens)
        outs[name] = process_output_dir("validation", d, dataset_path=tmp_path / f"{name}.jsonl")
    sel_true = (tmp_path / "out_true" / "selections.jsonl").read_bytes()
    sel_poison = (tmp_path / "out_poisoned" / "selections.jsonl").read_bytes()
    assert sel_true == sel_poison
    assert outs["poisoned"]["strategies"]["B"]["correct"] == 0
    for s in ("A", "B", "C1", "C2"):  # compute is identical, only correctness may differ
        assert outs["true"]["strategies"][s]["tokens_total"] == outs["poisoned"]["strategies"][s]["tokens_total"]
