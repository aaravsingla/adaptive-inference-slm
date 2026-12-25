"""Run the experiment: generate the shared sample pool, select, evaluate.

Examples:
    python scripts/run_experiment.py --smoke-test --split validation --max-eval-samples 8
    python scripts/run_experiment.py --split validation
    python scripts/run_experiment.py --split test --resume

Generations are appended to <output-dir>/generations.jsonl one question at a
time. With --resume, questions that already have every required sample are
skipped. Selection, evaluation and the summary are computed after generation.
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.evaluation.run_evaluation import REAL_RESULT_DIRS, process_output_dir  # noqa: E402
from src.inference.generate import generate_pool_for_question, get_eos_token_ids  # noqa: E402
from src.inference.strategies import STRATEGIES, required_sample_indices  # noqa: E402
from src.utils.logging import (append_jsonl, get_logger, load_config, read_json, read_jsonl,  # noqa: E402
                               read_jsonl_tolerant, write_json, write_jsonl)

log = get_logger()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke-test", action="store_true", help="use the offline mock model")
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--max-eval-samples", type=int, default=None, help="use only the first N questions (by id)")
    ap.add_argument("--seed", type=int, default=None, help="base seed for sampled outputs (default: config)")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--strategies", nargs="+", default=list(STRATEGIES), choices=list(STRATEGIES))
    ap.add_argument("--resume", action="store_true", help="skip question ids already fully logged")
    ap.add_argument("--config", default=None,
                    help="config file (default: configs/final.yaml if it exists, else configs/default.yaml)")
    return ap.parse_args(argv)


def resolve_config(path):
    if path:
        return Path(path).resolve()  # absolute, so it can be recorded relative to ROOT
    final = ROOT / "configs" / "final.yaml"
    return final if final.exists() else ROOT / "configs" / "default.yaml"


def load_completed(gen_path: Path, needed: list[int]) -> set[str]:
    """Return question ids with every needed sample logged; drop partial questions."""
    rows, dropped_tail = read_jsonl_tolerant(gen_path)
    if dropped_tail:
        log.warning("Dropping a partly written last line in %s", gen_path)
    have: dict[str, set[int]] = {}
    for r in rows:
        have.setdefault(r["question_id"], set()).add(r["sample_index"])
    done = {q for q, idx in have.items() if set(needed) <= idx}
    partial = set(have) - done
    if partial:
        log.warning("Dropping %d partially logged question(s): %s", len(partial), sorted(partial)[:5])
    if partial or dropped_tail:
        write_jsonl(gen_path, [r for r in rows if r["question_id"] in done])
    return done


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg_path = resolve_config(args.config)
    cfg = load_config(cfg_path)
    base_seed = args.seed if args.seed is not None else int(cfg["generation"]["base_seed"])
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        out = ROOT / "outputs" / ("smoke" if args.smoke_test else "") / args.split
    real_dirs = {(ROOT / "outputs" / d).resolve() for d in REAL_RESULT_DIRS}
    if args.smoke_test and out.resolve() in real_dirs:
        raise ValueError(f"--smoke-test may not write to the real result folder {out}")
    out.mkdir(parents=True, exist_ok=True)
    gen_path = out / "generations.jsonl"
    log.info("config=%s split=%s output=%s smoke=%s strategies=%s", cfg_path.name, args.split, out,
             args.smoke_test, args.strategies)

    dataset_path = ROOT / "data" / f"{args.split}.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(f"{dataset_path} not found; run `python -m src.data.generate_dataset` first")
    dataset = sorted(read_jsonl(dataset_path), key=lambda r: r["id"])
    if args.max_eval_samples:
        dataset = dataset[: args.max_eval_samples]
    question_ids = [d["id"] for d in dataset]
    needed = required_sample_indices(args.strategies)

    if gen_path.exists() and gen_path.stat().st_size > 0 and not args.resume:
        raise FileExistsError(f"{gen_path} already has data. Use --resume or a new --output-dir.")
    info_path = out / "run_info.json"
    if args.resume and info_path.exists():
        # A resumed run must use exactly the same settings as the earlier session(s).
        prev = read_json(info_path)
        for key, now in (("config", cfg), ("base_seed", base_seed), ("smoke_test", args.smoke_test)):
            if prev.get(key) != now:
                raise RuntimeError(f"--resume with a different {key!r} than the earlier run in {out}; refusing.")
    expected_model = "mock" if args.smoke_test else cfg["model"]["name"]
    logged_models = {r["model"] for r in read_jsonl_tolerant(gen_path)[0]}
    if logged_models - {expected_model}:
        raise RuntimeError(f"{gen_path} contains outputs from {sorted(logged_models)}, expected {expected_model}")
    done = load_completed(gen_path, needed) if args.resume else set()
    todo = [d for d in dataset if d["id"] not in done]
    log.info("%d questions total, %d already logged, %d to generate", len(dataset), len(done & set(question_ids)),
             len(todo))

    # Model ----------------------------------------------------------------
    if args.smoke_test:
        from src.models.mock_model import MOCK_MODEL_NAME, load_mock_model
        model, tokenizer = load_mock_model()
        model_name, load_info = MOCK_MODEL_NAME, {"model_name": MOCK_MODEL_NAME, "load_time_s": 0.0}
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("torch.cuda.is_available() is False; refusing to run the real experiment.")
        from src.models.load_model import load_real_model
        if todo:
            model, tokenizer, load_info = load_real_model(cfg)
            model_name = cfg["model"]["name"]
            log.info("Model loaded in %.1fs, %.0f MB allocated", load_info["load_time_s"],
                     load_info["gpu_mem_after_load_mb"])

    # Generation -------------------------------------------------------------
    t_start = time.perf_counter()
    if todo:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        eos_ids = get_eos_token_ids(model, tokenizer)
        log.info("EOS token ids: %s", eos_ids)
        for i, item in enumerate(todo, 1):
            rows = generate_pool_for_question(model, tokenizer, item["id"], item["question"], cfg, needed,
                                              base_seed, eos_ids, model_name)
            append_jsonl(gen_path, rows)
            if i % 5 == 0 or i == len(todo):
                el = time.perf_counter() - t_start
                mem = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
                log.info("progress %d/%d  elapsed %.0fs  eta %.0fs  peak_gpu_mem %.0f MB", i, len(todo), el,
                         el / i * (len(todo) - i), mem)
    gen_wall_s = time.perf_counter() - t_start

    # Run info (appended per session so resumed runs keep a full record) ----
    info = read_json(info_path) if (args.resume and info_path.exists()) else {"sessions": []}
    if todo:
        info["sessions"].append({
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "questions_generated": len(todo),
            "generation_wall_time_s": round(gen_wall_s, 2),
            "model_load": load_info,
            "peak_gpu_mem_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if torch.cuda.is_available() else None,
            "peak_gpu_mem_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1)
            if torch.cuda.is_available() else None,
        })
    info.update({
        "config_file": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
        "config": cfg,
        "base_seed": base_seed,
        "smoke_test": args.smoke_test,
        "split": args.split,
        "strategies": args.strategies,
        "n_questions": len(question_ids),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    })
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    write_json(info_path, info)

    # Selection + evaluation + summary --------------------------------------
    summary = process_output_dir(args.split, out, args.strategies, question_ids=question_ids, cfg=cfg)
    for s in args.strategies:
        m = summary["strategies"][s]
        log.info("%-2s %d/%d acc=%.3f avg_tokens=%.1f avg_lat=%.0fms trunc=%.3f invalid=%.3f", s, m["correct"],
                 m["n"], m["accuracy"], m["tokens_mean"], m["latency_mean_ms"], m["truncation_rate"],
                 m["invalid_rate"])
    log.info("done; results in %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
