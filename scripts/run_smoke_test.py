"""Offline smoke test: run the whole pipeline with the mock model.

Needs no model download and no GPU. Writes to outputs/smoke/<split>/ (never
to the real result folders) and checks that every expected file exists and
that every question was logged for every strategy.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_experiment import main as run_experiment  # noqa: E402
from src.utils.logging import read_json, read_jsonl  # noqa: E402

N = 12


def main() -> int:
    if not (ROOT / "data" / "validation.jsonl").exists():
        from src.data.generate_dataset import main as gen
        sys.argv = [sys.argv[0]]
        gen()
    out = ROOT / "outputs" / "smoke" / "validation"
    if out.exists():
        shutil.rmtree(out)
    run_experiment(["--smoke-test", "--split", "validation", "--max-eval-samples", str(N),
                    "--output-dir", str(out)])
    # Resume must be a no-op on a complete run.
    run_experiment(["--smoke-test", "--split", "validation", "--max-eval-samples", str(N),
                    "--output-dir", str(out), "--resume"])

    gens = read_jsonl(out / "generations.jsonl")
    sels = read_jsonl(out / "selections.jsonl")
    evals = read_jsonl(out / "evaluations.jsonl")
    summary = read_json(out / "summary.json")
    assert len(gens) == N * 5, len(gens)
    assert len({(g["question_id"], g["sample_index"]) for g in gens}) == N * 5
    assert len(sels) == len(evals) == N * 4
    assert all(g["model"] == "mock" for g in gens)
    assert set(summary["strategies"]) == {"A", "B", "C1", "C2"}
    assert (out / "summary.csv").exists()
    print(f"SMOKE TEST PASSED: {len(gens)} generations, {len(sels)} selections in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
