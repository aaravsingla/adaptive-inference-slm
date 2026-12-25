"""Format-only check of candidate prompt wordings on validation questions.
Selection criteria: truncation / invalid rates and whether working is shown.
Accuracy is NOT computed or used to choose the prompt.
Usage: python prompt_format_check.py variants.yaml [n_questions]"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import yaml
from src.utils.logging import load_config, read_jsonl, PROJECT_ROOT
from src.models.load_model import load_real_model
from src.inference.generate import generate_pool_for_question, get_eos_token_ids

VARIANTS = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
cfg = load_config()
model, tok, _ = load_real_model(cfg)
eos = get_eos_token_ids(model, tok)
qs = sorted(read_jsonl(PROJECT_ROOT / "data" / "validation.jsonl"), key=lambda r: r["id"])[:N]
for name, prompt in VARIANTS.items():
    cfg["prompt"] = prompt
    rows = []
    for q in qs:
        rows += generate_pool_for_question(model, tok, q["id"], q["question"], cfg, [0, 1, 2], 1234, eos, "qwen")
    n = len(rows)
    trunc = sum(r["stop_reason"] == "length" for r in rows)
    inval = sum(not r["is_valid"] for r in rows)
    no_work = sum(r["raw_output"].strip().lower().startswith("final answer") for r in rows)
    toks = sum(r["completion_tokens"] for r in rows) / n
    print(f"\n### {name}: outputs={n} truncated={trunc} invalid={inval} no_working={no_work} mean_tokens={toks:.1f}")
    for r in rows[:4] + [x for x in rows if not x["is_valid"]][:3]:
        print(f"--- {r['question_id']} idx{r['sample_index']} {r['stop_reason']} parsed={r['parsed_answer']}\n{r['raw_output']}")
