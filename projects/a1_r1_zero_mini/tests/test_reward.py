"""
projects/a1-r1-zero-mini/tests/test_reward.py — Unit tests for reward function.

Tests:
- extract_boxed: nested braces, multiple boxes, no box, empty box
- normalize_answer: fractions, \text{}, decimals, spaces, LaTeX commands
- compute_reward: correct match, wrong answer, format bonus, no box

Run:
    pytest projects/a1-r1-zero-mini/tests/test_reward.py -v
"""

import sys
from pathlib import Path

# Add project src to path (hyphenated dir can't be imported as module)
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest

from reward import (
    compute_reward,
    extract_boxed,
    normalize_answer,
)


class TestExtractBoxed:
    """Tests for extract_boxed()."""

    def test_simple_boxed(self):
        assert extract_boxed("The answer is \\boxed{42}.") == "42"

    def test_nested_braces_fraction(self):
        assert extract_boxed("Result: \\boxed{\\frac{1}{2}}") == "\\frac{1}{2}"

    def test_multiple_boxes_returns_last(self):
        text = "First \\boxed{1} then \\boxed{42}"
        assert extract_boxed(text) == "42"

    def test_no_boxed_returns_none(self):
        assert extract_boxed("The answer is 42.") is None

    def test_empty_boxed_returns_empty(self):
        assert extract_boxed("Answer: \\boxed{}") == ""

    def test_boxed_with_spaces(self):
        assert extract_boxed("Answer: \\boxed{  42  }") == "42"

    def test_boxed_with_newlines(self):
        text = "Let me think...\n\n\\boxed{42}\n\nThat's it."
        assert extract_boxed(text) == "42"

    def test_boxed_with_nested_expression(self):
        text = "\\boxed{\\frac{x + 1}{2}}"
        assert extract_boxed(text) == "\\frac{x + 1}{2}"

    def test_boxed_at_end_of_text(self):
        text = "After careful calculation: \\boxed{\\sqrt{2}}"
        assert extract_boxed(text) == "\\sqrt{2}"

    def test_boxed_with_negative_number(self):
        assert extract_boxed("Result: \\boxed{-42}") == "-42"


class TestNormalizeAnswer:
    """Tests for normalize_answer()."""

    def test_strip_whitespace(self):
        assert normalize_answer("  42  ") == "42"

    def test_fraction_normalization(self):
        assert normalize_answer("\\frac{1}{2}") == "1/2"

    def test_text_wrapper_removal(self):
        assert normalize_answer("\\text{42}") == "42"

    def test_decimal_trailing_zeros(self):
        assert normalize_answer("42.0") == "42"
        assert normalize_answer("3.50") == "3.5"

    def test_dollar_sign_removal(self):
        assert normalize_answer("$42$") == "42"

    def test_lowercase(self):
        assert normalize_answer("X") == "x"

    def test_leading_plus_removal(self):
        assert normalize_answer("+42") == "42"

    def test_latex_spaces(self):
        assert normalize_answer("a\\,b\\;c") == "a b c"

    def test_complex_expression(self):
        result = normalize_answer("\\frac{\\text{1}}{2}")
        assert result == "1/2"

    def test_none_input(self):
        assert normalize_answer(None) == ""


class TestComputeReward:
    """Tests for compute_reward()."""

    def test_correct_answer(self):
        reward = compute_reward("Answer: \\boxed{42}", "42")
        assert reward == 1.0

    def test_correct_answer_with_reasoning(self):
        text = "Let me solve this step by step.\n\n"
        text += "First, we note that x = 2.\n"
        text += "Then, y = 2 * 21 = 42.\n\n"
        text += "Therefore, \\boxed{42}"
        reward = compute_reward(text, "42")
        assert reward == 1.0

    def test_wrong_answer(self):
        reward = compute_reward("Answer: \\boxed{43}", "42")
        assert reward == 0.1  # format bonus

    def test_no_boxed(self):
        reward = compute_reward("The answer is 42", "42")
        assert reward == 0.0

    def test_fraction_match(self):
        reward = compute_reward("\\boxed{\\frac{1}{2}}", "1/2")
        assert reward == 1.0

    def test_case_insensitive(self):
        reward = compute_reward("\\boxed{X}", "x")
        assert reward == 1.0

    def test_decimal_match(self):
        reward = compute_reward("\\boxed{42.0}", "42")
        assert reward == 1.0

    def test_format_bonus_custom(self):
        reward = compute_reward("\\boxed{wrong}", "correct", format_bonus=0.2)
        assert reward == 0.2

    def test_empty_boxed_gives_format_bonus(self):
        reward = compute_reward("\\boxed{}", "42")
        assert reward == 0.1  # empty box still counts as format

    def test_negative_number_match(self):
        reward = compute_reward("\\boxed{-42}", "-42")
        assert reward == 1.0
