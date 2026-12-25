"""Deterministic final-answer parser (spec section 5).

Rules:
- The answer is the number that directly follows the LAST "Final answer:"
  marker in the text. The marker match ignores letter case and tolerates
  markdown bold around the marker (e.g. "**Final answer:** 42").
- Harmless formatting is normalised: surrounding whitespace, thousands
  commas ("1,234"), a leading "+", integer-valued decimals ("42.0"), and
  the Unicode minus sign.
- The number must be a complete answer: if it is immediately followed by an
  arithmetic operator, "=", a second number ("12, 13"), or more digits
  (e.g. "Final answer: 3 + 4 = 7" or "Final answer: 42.5"), the output is invalid.
- No marker, or no integer right after the marker -> invalid (None).
- A number that only appears elsewhere in the text is never used.
"""
from __future__ import annotations

import re
from typing import Optional

_MARKER = re.compile(r"final\s+answer\s*(?:\*\*)?\s*:", re.IGNORECASE)
# Optional markdown/latex wrappers directly before the number.
_PREFIX = re.compile(r"\s*(?:\*\*|\$|\\\(|\s)*")
_NUMBER = re.compile(r"([+-]?)(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?")
# What may legally follow the number: end of text, whitespace, sentence
# punctuation, closing markup, or a word (a unit such as "apples").
# A lone "*" is multiplication; "**" is closing markdown bold and is allowed.
_FORBIDDEN_NEXT = re.compile(
    r"\s*(?:[+\-/×÷^=]|\*(?!\*)|\(\s*\d|[xX]\s*\d|times\s+\d|\d|\.\d|,\s*\d)", re.IGNORECASE)


def parse_final_answer(text: Optional[str]) -> Optional[int]:
    """Return the integer final answer, or None if the output is invalid."""
    if not text:
        return None
    text = text.replace("−", "-")  # Unicode minus sign -> ASCII hyphen-minus
    markers = list(_MARKER.finditer(text))
    if not markers:
        return None
    pos = markers[-1].end()
    prefix = _PREFIX.match(text, pos)
    pos = prefix.end() if prefix else pos
    m = _NUMBER.match(text, pos)
    if not m:
        return None
    sign, digits, frac = m.group(1), m.group(2), m.group(3)
    if frac is not None and set(frac) != {"0"}:
        return None  # non-integer value such as 42.5
    rest = text[m.end():]
    if _FORBIDDEN_NEXT.match(rest):
        return None  # number is the start of an expression, not an answer
    value = int(digits.replace(",", ""))
    return -value if sign == "-" else value
