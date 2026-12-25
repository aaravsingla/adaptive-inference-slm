"""Answer-selection strategies A, B, C1, C2 (spec section 6).

Policy isolation: a strategy receives only the question text and a
`SamplePool` built from `Candidate` objects. A `Candidate` holds model
outputs only (parsed answer, validity, stop reason, tokens, latency); it has
no field for reference answers, correctness, split or any dataset metadata,
and the pool refuses anything that is not a `Candidate`. The pool hands out
sampled outputs strictly in order (1, 2, 3, 4) and records which ones were
used, so a strategy is charged exactly for the outputs it drew.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

GREEDY_INDEX = 0
SAMPLED_INDICES = (1, 2, 3, 4)
STRATEGIES = ("A", "B", "C1", "C2")


@dataclass(frozen=True)
class Candidate:
    """One model output, as seen by a strategy. Contains no labels."""
    sample_index: int
    parsed_answer: Optional[int]
    is_valid: bool
    stop_reason: str
    completion_tokens: int
    latency_ms: float

    @classmethod
    def from_generation_row(cls, row: dict) -> "Candidate":
        """Build from a generation-log row, copying only model-output fields."""
        return cls(sample_index=int(row["sample_index"]), parsed_answer=row["parsed_answer"],
                   is_valid=bool(row["is_valid"]), stop_reason=row["stop_reason"],
                   completion_tokens=int(row["completion_tokens"]), latency_ms=float(row["latency_ms"]))


class SamplePool:
    """Ordered access to one question's outputs; records every output used."""

    def __init__(self, candidates: Sequence[Candidate]):
        by_index = {}
        for c in candidates:
            if type(c) is not Candidate:
                raise TypeError("SamplePool accepts only Candidate objects")
            by_index[c.sample_index] = c
        self._by_index = by_index
        self._next_sampled = 0
        self.used: list[Candidate] = []

    def greedy(self) -> Candidate:
        c = self._by_index[GREEDY_INDEX]
        self.used.append(c)
        return c

    def next_sample(self) -> Candidate:
        """Return the next sampled output in the fixed order 1, 2, 3, 4."""
        if self._next_sampled >= len(SAMPLED_INDICES):
            raise IndexError("All sampled outputs already used")
        idx = SAMPLED_INDICES[self._next_sampled]
        self._next_sampled += 1
        c = self._by_index[idx]
        self.used.append(c)
        return c


def majority_vote(cands: Sequence[Candidate]) -> Optional[int]:
    """Most votes among valid answers; ties go to the answer seen earliest in
    sample order; None (failure) if no output is valid."""
    ordered = sorted(cands, key=lambda c: c.sample_index)
    valid = [c.parsed_answer for c in ordered if c.is_valid]
    if not valid:
        return None
    counts = Counter(valid)
    top = max(counts.values())
    for ans in valid:  # first appearance in sample order
        if counts[ans] == top:
            return ans
    raise AssertionError("unreachable")


def _first_two_agree(c1: Candidate, c2: Candidate) -> bool:
    return c1.is_valid and c2.is_valid and c1.parsed_answer == c2.parsed_answer


def strategy_a(question: str, pool: SamplePool) -> Optional[int]:
    """Greedy baseline: the greedy output's answer (failure if invalid)."""
    g = pool.greedy()
    return g.parsed_answer if g.is_valid else None


def strategy_b(question: str, pool: SamplePool) -> Optional[int]:
    """Fixed majority voting over sampled outputs 1-4."""
    return majority_vote([pool.next_sample() for _ in range(4)])


def strategy_c1(question: str, pool: SamplePool) -> Optional[int]:
    """Strict agreement: stop if samples 1 and 2 agree, else vote over 1-4."""
    s1, s2 = pool.next_sample(), pool.next_sample()
    if _first_two_agree(s1, s2):
        return s1.parsed_answer
    s3, s4 = pool.next_sample(), pool.next_sample()
    return majority_vote([s1, s2, s3, s4])


def strategy_c2(question: str, pool: SamplePool) -> Optional[int]:
    """Early majority: stop at 2 on agreement, at 3 if an answer has >= 2 votes, else vote over 1-4."""
    s1, s2 = pool.next_sample(), pool.next_sample()
    if _first_two_agree(s1, s2):
        return s1.parsed_answer
    s3 = pool.next_sample()
    counts = Counter(c.parsed_answer for c in (s1, s2, s3) if c.is_valid)
    leaders = [a for a, n in counts.items() if n >= 2]
    if leaders:
        assert len(leaders) == 1  # with 3 votes at most one answer can reach 2
        return leaders[0]
    s4 = pool.next_sample()
    return majority_vote([s1, s2, s3, s4])


STRATEGY_FUNCS: dict[str, Callable[[str, SamplePool], Optional[int]]] = {
    "A": strategy_a, "B": strategy_b, "C1": strategy_c1, "C2": strategy_c2,
}


@dataclass
class StrategyResult:
    strategy: str
    sample_indices_used: list[int]
    num_generations: int
    selected_answer: Optional[int]  # None means failure
    tokens_charged: int
    latency_charged_ms: float
    stopped_early: Optional[bool]  # C1/C2: stopped after the first two samples
    candidate_answers: list[Optional[int]] = field(default_factory=list)
    used_valid: list[bool] = field(default_factory=list)
    used_stop_reasons: list[str] = field(default_factory=list)


def apply_strategy(strategy: str, question: str, candidates: Sequence[Candidate]) -> StrategyResult:
    """Run one strategy on one question and charge it for the outputs it used."""
    pool = SamplePool(candidates)
    answer = STRATEGY_FUNCS[strategy](question, pool)
    used = pool.used
    return StrategyResult(
        strategy=strategy,
        sample_indices_used=[c.sample_index for c in used],
        num_generations=len(used),
        selected_answer=answer,
        tokens_charged=sum(c.completion_tokens for c in used),
        latency_charged_ms=round(sum(c.latency_ms for c in used), 3),
        stopped_early=(len(used) == 2) if strategy in ("C1", "C2") else None,
        candidate_answers=[c.parsed_answer for c in used],
        used_valid=[c.is_valid for c in used],
        used_stop_reasons=[c.stop_reason for c in used],
    )


def required_sample_indices(strategies: Sequence[str]) -> list[int]:
    idx = set()
    for s in strategies:
        idx |= {GREEDY_INDEX} if s == "A" else set(SAMPLED_INDICES)
    return sorted(idx)
