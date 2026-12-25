"""Independent recomputation of test-set metrics from raw generations.

Implemented from project_spec.md sections 5, 6 and 8 only. Imports nothing
from the project. Reads outputs/test/generations.jsonl and data/test.jsonl,
writes outputs/test/verification/recomputed.json.
"""
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "outputs" / "test" / "generations.jsonl"
DATA = ROOT / "data" / "test.jsonl"
OUT = ROOT / "outputs" / "test" / "verification" / "recomputed.json"
BOOT_SEED = 777
N_BOOT = 10_000

# ---------------------------------------------------------------- parsing
MARKER = re.compile(r"(?:\*\*)?Final answer:(?:\*\*)?")
# integer, optionally with thousands commas, optional sign, optional .0+ ;
# must not be followed by more digits or a non-zero decimal part.
NUMBER = re.compile(
    r"[ \t]*(?:\*\*)?[ \t]*([+-]?)[ \t]*((?:\d{1,3}(?:,\d{3})+)|\d+)(\.0+)?(?![\d,]*\d)(?!\.\d)"
)


def parse(raw):
    """Return int or None. Uses the LAST 'Final answer:' marker."""
    markers = list(MARKER.finditer(raw))
    if not markers:
        return None
    tail = raw[markers[-1].end():]
    m = NUMBER.match(tail)
    if not m:
        return None
    sign, digits, _ = m.groups()
    val = int(digits.replace(",", ""))
    return -val if sign == "-" else val


# ---------------------------------------------------------------- voting
def vote(outputs):
    """outputs: list of dicts with 'ans' (int or None = invalid). None result = failure."""
    counts = Counter()
    first = {}
    for i, o in enumerate(outputs):
        if o["ans"] is None:
            continue
        counts[o["ans"]] += 1
        first.setdefault(o["ans"], i)
    if not counts:
        return None
    best = max(counts.values())
    return min((a for a, c in counts.items() if c == best), key=lambda a: first[a])


def strat_A(s):
    return s[0]["ans"], [s[0]], False


def strat_B(s):
    used = [s[i] for i in (1, 2, 3, 4)]
    return vote(used), used, False


def _agree2(s):
    a, b = s[1]["ans"], s[2]["ans"]
    return a is not None and a == b


def strat_C1(s):
    if _agree2(s):
        return s[1]["ans"], [s[1], s[2]], True
    used = [s[i] for i in (1, 2, 3, 4)]
    return vote(used), used, False


def strat_C2(s):
    if _agree2(s):
        return s[1]["ans"], [s[1], s[2]], True
    used = [s[i] for i in (1, 2, 3)]
    c = Counter(o["ans"] for o in used if o["ans"] is not None)
    if c and max(c.values()) >= 2:
        return vote(used), used, False
    used = [s[i] for i in (1, 2, 3, 4)]
    return vote(used), used, False


STRATS = {"A": strat_A, "B": strat_B, "C1": strat_C1, "C2": strat_C2}


def main():
    gens = [json.loads(l) for l in GEN.read_text(encoding="utf-8").splitlines() if l.strip()]
    qs = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines() if l.strip()]
    ref = {q["id"]: int(q["reference_answer"]) for q in qs}
    cat = {q["id"]: q["category"] for q in qs}

    pool = defaultdict(dict)
    disagreements = []
    for g in gens:
        raw_val = parse(g["raw_output"])
        trunc = g["stop_reason"] == "length"
        ans = None if trunc else raw_val
        valid = ans is not None
        if raw_val != g["parsed_answer"] or valid != g["is_valid"]:
            disagreements.append({
                "question_id": g["question_id"], "sample_index": g["sample_index"],
                "stop_reason": g["stop_reason"],
                "my_parsed": raw_val, "my_valid": valid,
                "logged_parsed": g["parsed_answer"], "logged_valid": g["is_valid"],
            })
        pool[g["question_id"]][g["sample_index"]] = {
            "idx": g["sample_index"], "ans": ans, "raw_val": raw_val, "trunc": trunc,
            "tok": int(g["completion_tokens"]), "lat": float(g["latency_ms"]),
        }
    assert set(pool) == set(ref), "question id mismatch"
    for qid in pool:
        assert sorted(pool[qid]) == [0, 1, 2, 3, 4], qid
    qids = sorted(ref)
    n = len(qids)

    res = {
        "n_questions": n, "n_generations": len(gens),
        "bootstrap_seed": BOOT_SEED, "n_bootstrap": N_BOOT,
        "bootstrap_method": "paired, resample question indices with replacement, numpy default_rng, percentile 2.5/97.5",
        "parse_check": {
            "n_disagreements_value_or_validity": len(disagreements),
            "n_value_disagreements": sum(d["my_parsed"] != d["logged_parsed"] for d in disagreements),
            "n_validity_disagreements": sum(d["my_valid"] != d["logged_valid"] for d in disagreements),
            "n_truncated_total": sum(g["stop_reason"] == "length" for g in gens),
            "n_invalid_total_mine": sum(pool[q][i]["ans"] is None for q in qids for i in range(5)),
            "n_invalid_not_truncated_mine": sum(
                pool[q][i]["ans"] is None and not pool[q][i]["trunc"] for q in qids for i in range(5)),
            "disagreements": disagreements,
        },
        "strategies": {},
    }
    correct_vec = {}
    per_q = {}
    for name, fn in STRATS.items():
        corr, toks, lats, ngen, early, used_all = [], [], [], [], [], []
        fail = 0
        sel = {}
        for q in qids:
            ans, used, e = fn(pool[q])
            sel[q] = {"answer": ans, "indices": [o["idx"] for o in used], "early": e,
                      "correct": int(ans is not None and ans == ref[q])}
            fail += ans is None
            corr.append(int(ans is not None and ans == ref[q]))
            toks.append(sum(o["tok"] for o in used))
            lats.append(sum(o["lat"] for o in used))
            ngen.append(len(used))
            early.append(e)
            used_all.extend(used)
        corr = np.array(corr)
        correct_vec[name] = corr
        per_q[name] = sel
        n_used = len(used_all)
        d = {
            "correct": int(corr.sum()), "n": n, "accuracy": float(corr.mean()),
            "total_tokens": int(sum(toks)), "mean_tokens": float(np.mean(toks)),
            "median_tokens": float(statistics.median(toks)),
            "total_latency_ms": float(sum(lats)), "mean_latency_ms": float(np.mean(lats)),
            "median_latency_ms": float(statistics.median(lats)),
            "avg_generations": float(np.mean(ngen)),
            "n_outputs_used": n_used,
            "n_truncated_used": int(sum(o["trunc"] for o in used_all)),
            "n_invalid_used": int(sum(o["ans"] is None for o in used_all)),
            "n_invalid_not_truncated_used": int(sum(o["ans"] is None and not o["trunc"] for o in used_all)),
            "truncation_rate": sum(o["trunc"] for o in used_all) / n_used,
            "invalid_rate": sum(o["ans"] is None for o in used_all) / n_used,
            "n_failures": int(fail), "failure_rate": fail / n,
            "token_efficiency": float(corr.sum() / sum(toks)),
            "per_category": {},
        }
        for c in sorted(set(cat.values())):
            idx = [i for i, q in enumerate(qids) if cat[q] == c]
            d["per_category"][c] = {"correct": int(corr[idx].sum()), "n": len(idx),
                                    "accuracy": float(corr[idx].mean())}
        if name in ("C1", "C2"):
            e = np.array(early)
            sa = np.array(ngen)
            d["n_stopped_after_2"] = int(e.sum())
            d["frac_stopped_after_2"] = float(e.mean())
            d["n_needed_additional"] = int((~e).sum())
            d["frac_needed_additional"] = float((~e).mean())
            d["correct_stopped_early"] = int(corr[e].sum())
            d["acc_stopped_early"] = float(corr[e].mean())
            d["correct_needed_additional"] = int(corr[~e].sum())
            d["acc_needed_additional"] = float(corr[~e].mean())
            d["stop_count_distribution"] = {str(k): int((sa == k).sum()) for k in (2, 3, 4)}
            if name == "C2":
                lt4 = sa < 4
                d["alt_n_stopped_before_4"] = int(lt4.sum())
                d["alt_acc_stopped_before_4"] = float(corr[lt4].mean())
                d["alt_acc_used_all_4"] = float(corr[~lt4].mean())
        res["strategies"][name] = d

    rng = np.random.default_rng(BOOT_SEED)
    boot_idx = rng.integers(0, n, size=(N_BOOT, n))
    comps = {}
    for a, b in (("C1", "B"), ("C2", "B"), ("B", "A")):
        diff = correct_vec[a] - correct_vec[b]
        bs = diff[boot_idx].mean(axis=1) * 100
        comps[f"{a}-{b}"] = {
            "acc_diff_pp": float(diff.mean() * 100),
            "ci95_pp": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "n_only_first_correct": int(((correct_vec[a] == 1) & (correct_vec[b] == 0)).sum()),
            "n_only_second_correct": int(((correct_vec[a] == 0) & (correct_vec[b] == 1)).sum()),
        }
    btok = res["strategies"]["B"]["total_tokens"]
    blat = res["strategies"]["B"]["total_latency_ms"]
    for s in ("C1", "C2"):
        comps[f"{s}_relative_token_savings_vs_B"] = 1 - res["strategies"][s]["total_tokens"] / btok
        comps[f"{s}_relative_latency_savings_vs_B"] = 1 - res["strategies"][s]["total_latency_ms"] / blat
    res["comparisons"] = comps

    mk = {}
    for k in (1, 2, 4):
        c = fails = 0
        for q in qids:
            a = vote([pool[q][i] for i in range(1, k + 1)])
            fails += a is None
            c += int(a is not None and a == ref[q])
        tk = sum(pool[q][i]["tok"] for q in qids for i in range(1, k + 1))
        mk[str(k)] = {"correct": c, "accuracy": c / n, "failures": fails,
                      "tokens_total": tk, "tokens_mean": tk / n}
    res["majority_first_k"] = mk
    res["selections"] = per_q

    OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for name, d in res["strategies"].items():
        print(name, {k: v for k, v in d.items() if k != "per_category"})
        print("   cats", {c: (v["correct"], v["n"]) for c, v in d["per_category"].items()})
    print(json.dumps(comps, indent=1))
    print(mk)
    print("parse disagreements:", len(disagreements))
    for x in disagreements:
        print("  ", x)


if __name__ == "__main__":
    main()
