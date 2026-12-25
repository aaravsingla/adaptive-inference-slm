"""C1/C2 stopping rules, voting and tie-break (spec section 6)."""
import pytest

from src.inference.strategies import Candidate, SamplePool, apply_strategy, majority_vote

INVALID = "invalid"


def make(answers, greedy=0, tokens=None):
    """Build a pool: greedy answer at index 0, then sampled answers at 1..4.
    Use INVALID for an output with no valid answer."""
    tokens = tokens or [10, 11, 12, 13, 14]
    vals = [greedy] + list(answers)
    out = []
    for i, a in enumerate(vals):
        valid = a is not INVALID
        out.append(Candidate(sample_index=i, parsed_answer=a if valid else None, is_valid=valid,
                             stop_reason="eos", completion_tokens=tokens[i], latency_ms=100.0 * (i + 1)))
    return out


# ---------------- voting and tie-break ----------------

def test_majority_simple():
    assert majority_vote(make([5, 5, 7, 5])[1:]) == 5


def test_tie_break_earliest_in_sample_order():
    assert majority_vote(make([7, 5, 5, 7])[1:]) == 7      # 7 seen first (sample 1)
    assert majority_vote(make([5, 7, 7, 5])[1:]) == 5
    assert majority_vote(make([3, 4, 5, 6])[1:]) == 3      # four-way tie
    assert majority_vote(make([INVALID, 9, 8, 8])[1:]) == 8  # 8 has more votes
    assert majority_vote(make([INVALID, 9, 8, INVALID])[1:]) == 9


def test_tie_break_ignores_input_order():
    cands = make([7, 5, 5, 7])[1:]
    assert majority_vote(list(reversed(cands))) == 7


def test_vote_all_invalid_is_failure():
    assert majority_vote(make([INVALID] * 4)[1:]) is None


def test_truncated_outputs_do_not_vote():
    c = make([5, 6, 6, 5])
    # Mark samples 2 and 3 truncated -> invalid even though the parser found a number.
    c[2] = Candidate(2, 6, False, "length", 96, 1.0)
    c[3] = Candidate(3, 6, False, "length", 96, 1.0)
    assert majority_vote(c[1:]) == 5


# ---------------- A and B ----------------

def test_a_uses_greedy_only():
    r = apply_strategy("A", "q", make([1, 2, 3, 4], greedy=9))
    assert r.selected_answer == 9 and r.sample_indices_used == [0] and r.tokens_charged == 10
    assert r.latency_charged_ms == 100.0


def test_a_invalid_greedy_is_failure():
    r = apply_strategy("A", "q", make([1, 1, 1, 1], greedy=INVALID))
    assert r.selected_answer is None


def test_b_uses_all_four():
    r = apply_strategy("B", "q", make([4, 4, 2, 2]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 4
    assert r.tokens_charged == 11 + 12 + 13 + 14 and r.num_generations == 4
    assert r.latency_charged_ms == 200 + 300 + 400 + 500


# ---------------- C1 ----------------

def test_c1_stops_on_agreement():
    r = apply_strategy("C1", "q", make([8, 8, 1, 1]))
    assert r.selected_answer == 8 and r.sample_indices_used == [1, 2] and r.stopped_early is True
    assert r.tokens_charged == 11 + 12 and r.latency_charged_ms == 200 + 300


def test_c1_continues_on_disagreement():
    r = apply_strategy("C1", "q", make([8, 9, 9, 1]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 9 and r.stopped_early is False
    assert r.tokens_charged == 11 + 12 + 13 + 14 and r.latency_charged_ms == 200 + 300 + 400 + 500


def test_c1_continues_when_one_invalid():
    r = apply_strategy("C1", "q", make([8, INVALID, 8, 2]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 8


def test_c1_continues_when_both_invalid():
    r = apply_strategy("C1", "q", make([INVALID, INVALID, 3, 4]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 3  # tie 3 vs 4 -> earliest


def test_c1_tie_after_four():
    r = apply_strategy("C1", "q", make([8, 9, 9, 8]))
    assert r.selected_answer == 8  # 2-2 tie, 8 appeared first


def test_c1_all_invalid_failure():
    r = apply_strategy("C1", "q", make([INVALID] * 4))
    assert r.selected_answer is None and r.num_generations == 4


# ---------------- C2 ----------------

def test_c2_stops_on_agreement():
    r = apply_strategy("C2", "q", make([8, 8, 1, 1]))
    assert r.selected_answer == 8 and r.sample_indices_used == [1, 2] and r.stopped_early is True
    assert r.tokens_charged == 11 + 12 and r.latency_charged_ms == 200 + 300


def test_c2_third_sample_path_stops():
    r = apply_strategy("C2", "q", make([8, 9, 9, 1]))
    assert r.sample_indices_used == [1, 2, 3] and r.selected_answer == 9 and r.stopped_early is False
    assert r.tokens_charged == 11 + 12 + 13 and r.latency_charged_ms == 200 + 300 + 400


def test_c2_third_sample_matches_first():
    r = apply_strategy("C2", "q", make([8, 9, 8, 9]))
    assert r.sample_indices_used == [1, 2, 3] and r.selected_answer == 8


def test_c2_third_sample_after_invalid():
    r = apply_strategy("C2", "q", make([INVALID, 6, 6, 1]))
    assert r.sample_indices_used == [1, 2, 3] and r.selected_answer == 6


def test_c2_fourth_sample_path():
    r = apply_strategy("C2", "q", make([1, 2, 3, 3]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 3
    assert r.tokens_charged == 11 + 12 + 13 + 14 and r.latency_charged_ms == 200 + 300 + 400 + 500


def test_c2_fourth_sample_tie_break():
    r = apply_strategy("C2", "q", make([1, 2, 3, 2]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 2
    r = apply_strategy("C2", "q", make([1, 2, 3, 4]))
    assert r.selected_answer == 1  # all distinct -> earliest


def test_c2_invalids_need_fourth():
    r = apply_strategy("C2", "q", make([INVALID, INVALID, 5, INVALID]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 5
    r = apply_strategy("C2", "q", make([INVALID] * 4))
    assert r.selected_answer is None and r.num_generations == 4


def test_c2_two_invalid_do_not_count_as_agreement():
    r = apply_strategy("C2", "q", make([INVALID, INVALID, 4, 4]))
    assert r.sample_indices_used == [1, 2, 3, 4] and r.selected_answer == 4


# ---------------- pool behaviour ----------------

def test_pool_order_enforced_and_exhaustion():
    pool = SamplePool(make([1, 2, 3, 4]))
    assert [pool.next_sample().sample_index for _ in range(4)] == [1, 2, 3, 4]
    with pytest.raises(IndexError):
        pool.next_sample()


def test_c1_always_selects_same_answer_as_b_exhaustive():
    """Property used in the report: with 4 samples and the earliest-first tie-break,
    C1 can never select a different answer from B (checked over every pattern of
    4 outputs drawn from 3 answers + invalid)."""
    import itertools
    alphabet = [1, 2, 3, 4, INVALID]  # 4 distinct answers + invalid: every equality pattern of 4 outputs
    for combo in itertools.product(alphabet, repeat=4):
        c = make(list(combo))
        assert apply_strategy("C1", "q", c).selected_answer == apply_strategy("B", "q", c).selected_answer, combo


def test_c2_differs_from_b_only_on_abba_ties():
    """C2 can differ from B only when samples 1-4 split 2-2 with sample 3 matching sample 2
    (B's tie-break then prefers sample 1's answer, C2 already stopped on sample 3's)."""
    import itertools
    alphabet = [1, 2, 3, 4, INVALID]  # 4 distinct answers + invalid: every equality pattern of 4 outputs
    for combo in itertools.product(alphabet, repeat=4):
        c = make(list(combo))
        b, c2 = apply_strategy("B", "q", c).selected_answer, apply_strategy("C2", "q", c).selected_answer
        if b != c2:
            s1, s2, s3, s4 = combo
            assert INVALID not in combo and s1 == s4 and s2 == s3 and s1 != s2, combo
