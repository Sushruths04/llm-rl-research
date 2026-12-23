"""
projects/a2-prm-tree-search/tests/test_step_splitter.py — Tests for step splitting.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import pytest

from step_splitter import (
    build_partial_chains,
    extract_step_labels,
    split_by_newlines,
    split_by_step_markers,
    split_reasoning_chain,
)


class TestSplitByNewlines:
    def test_basic_split(self):
        text = "First step.\n\nSecond step.\n\nThird step."
        steps = split_by_newlines(text)
        assert len(steps) == 3
        assert steps[0] == "First step."

    def test_filters_short_steps(self):
        text = "Short.\n\nThis is a longer step with enough content."
        steps = split_by_newlines(text, min_length=10)
        assert len(steps) == 1
        assert "longer" in steps[0]

    def test_handles_multiple_newlines(self):
        text = "Step 1.\n\n\n\nStep 2."
        steps = split_by_newlines(text)
        assert len(steps) == 2


class TestSplitByStepMarkers:
    def test_step_markers(self):
        text = "Step 1: First.\nStep 2: Second.\nStep 3: Third."
        steps = split_by_step_markers(text)
        assert len(steps) >= 2

    def test_no_markers_returns_all(self):
        text = "Just plain text without markers."
        steps = split_by_step_markers(text)
        assert len(steps) <= 1


class TestSplitReasoningChain:
    def test_auto_fallback(self):
        text = "First.\n\nSecond.\n\nThird."
        steps = split_reasoning_chain(text, method="auto")
        assert len(steps) == 3

    def test_forced_newlines(self):
        text = "A.\n\nB.\n\nC."
        steps = split_reasoning_chain(text, method="newlines")
        assert len(steps) == 3


class TestBuildPartialChains:
    def test_cumulative(self):
        steps = ["Step 1", "Step 2", "Step 3"]
        partials = build_partial_chains(steps)
        assert len(partials) == 3
        assert "Step 1" in partials[0]
        assert "Step 1" in partials[1]
        assert "Step 2" in partials[1]
        assert "Step 3" in partials[2]

    def test_single_step(self):
        steps = ["Only step"]
        partials = build_partial_chains(steps)
        assert len(partials) == 1
        assert partials[0] == "Only step"


class TestExtractStepLabels:
    def test_math_shepherd_format(self):
        text = "Step 1.\n\n+ Step 2.\n\n- Step 3."
        steps = ["Step 1.", "Step 2.", "Step 3."]
        labels = extract_step_labels(text, steps)
        assert labels is not None

    def test_no_labels_returns_none(self):
        text = "Step 1.\n\nStep 2."
        steps = ["Step 1.", "Step 2."]
        labels = extract_step_labels(text, steps)
        assert labels is None
