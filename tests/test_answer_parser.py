import pytest

from src.evaluation.answer_parser import parse_final_answer


@pytest.mark.parametrize("text,expected", [
    ("12 + 30 = 42\nFinal answer: 42", 42),                 # correct format
    ("Final answer: 41", 41),                                # a (possibly wrong) answer is still parsed
    ("Total is big.\nFinal answer: 1,234", 1234),            # comma-formatted
    ("Final answer: 1,234,567", 1234567),
    ("Final answer:   42  ", 42),                            # whitespace
    ("Final answer:42", 42),
    ("Final answer: +42", 42),                               # leading plus
    ("Final answer: 42.0", 42),                              # equivalent integer form
    ("Final answer: 42.00.", 42),
    ("Final answer: -7", -7),
    ("Final answer: 42.", 42),                               # sentence full stop
    ("final answer: 42", 42),                                # letter case
    ("**Final answer:** 42", 42),                            # markdown bold
    ("Final answer: **42**", 42),
    ("Final answer: 42 apples", 42),                         # trailing unit word
    ("Final answer: 10\nWait.\nFinal answer: 12", 12),       # last marker wins
    ("Final answer: 42 (forty-two)", 42),                    # parenthetical words
    ("Final answer: −7", -7),                            # Unicode minus sign
])
def test_valid_answers(text, expected):
    assert parse_final_answer(text) == expected


@pytest.mark.parametrize("text", [
    "",
    None,
    "The answer is 42.",                                     # missing marker
    "42",
    "Final answer:",                                         # marker without number
    "Final answer: forty-two",
    "Final answer: 42.5",                                    # not an integer
    "Final answer: 3 + 4 = 7",                               # an expression, not an answer
    "Final answer: 1,23",                                    # malformed comma grouping
    "Final answer: \\boxed{42}",
    "Final answer: x = 42",
    "Final answer: 6 * 7",
    "Final answer: 6 x 7",
    "Final answer: 6 times 7",
    "Final answer: 12, 13",                                  # two numbers
    "Final answer: 6 (7)",
])
def test_invalid_answers(text):
    assert parse_final_answer(text) is None


def test_never_accepts_number_elsewhere_in_text():
    # The reference number 42 appears in the working but not after the marker.
    text = "6 * 7 = 42, so the result is 42.\nFinal answer: 41"
    assert parse_final_answer(text) == 41
    text = "6 * 7 = 42, so the result is 42."
    assert parse_final_answer(text) is None
    text = "We get 42.\nFinal answer: unknown"
    assert parse_final_answer(text) is None


def test_deterministic():
    text = "Final answer: 1,000"
    assert all(parse_final_answer(text) == 1000 for _ in range(5))
