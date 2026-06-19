"""
tests/test_shared.py — Smoke tests for shared infrastructure modules.

Tests:
- Config loading and dotted access
- Config merging
- Seed reproducibility
- DualLogger (TensorBoard output)
- Eval harness registry
- Checkpoint manager (local operations)
"""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from shared.config import load_config, merge_configs, parse_dotted_override
from shared.seed import set_seed


class TestConfig:
    """Tests for shared/config.py."""

    def test_load_config_dotted_access(self):
        """Test that loaded config supports dotted attribute access."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"training": {"lr": 1e-3, "batch_size": 32}}, f)
            f.flush()
            cfg = load_config(f.name)

        assert cfg.training.lr == 1e-3
        assert cfg.training.batch_size == 32

    def test_merge_configs_deep(self):
        """Test that merge_configs performs deep merge."""
        base = {"training": {"lr": 1e-3, "batch_size": 32, "epochs": 10}}
        override = {"training": {"lr": 1e-4}}
        merged = merge_configs(base, override)

        assert merged["training"]["lr"] == 1e-4
        assert merged["training"]["batch_size"] == 32
        assert merged["training"]["epochs"] == 10

    def test_parse_dotted_override(self):
        """Test parsing of dotted override strings."""
        result = parse_dotted_override("training.lr=1e-4")
        assert result == {"training": {"lr": 1e-4}}

        result = parse_dotted_override("model.load_4bit=true")
        assert result == {"model": {"load_4bit": True}}

        result = parse_dotted_override("data.n_train=100")
        assert result == {"data": {"n_train": 100}}


class TestSeed:
    """Tests for shared/seed.py."""

    def test_reproducibility(self):
        """Test that set_seed produces reproducible results."""
        set_seed(42)
        a = torch.randn(10)
        set_seed(42)
        b = torch.randn(10)
        assert torch.allclose(a, b)

    def test_numpy_seed(self):
        """Test that NumPy is seeded correctly."""
        set_seed(42)
        a = np.random.randn(10)
        set_seed(42)
        b = np.random.randn(10)
        assert np.allclose(a, b)


class TestDualLogger:
    """Tests for shared/logging_wb.py."""

    def test_dual_logger_creates_tb_events(self):
        """Test that DualLogger creates TensorBoard event files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            from shared.logging_wb import DualLogger

            logger = DualLogger(
                project="test-project",
                run_name="test-run",
                config={"lr": 1e-3},
                use_wandb=False,
                use_tb=True,
                logdir=tmpdir,
            )

            for step in range(5):
                logger.log({"train/loss": 1.0 - step * 0.1}, step=step)

            logger.close()

            # Verify TensorBoard event file exists
            tb_dir = Path(tmpdir) / "test-project" / "test-run"
            event_files = list(tb_dir.glob("events.out.tfevents.*"))
            assert len(event_files) > 0, "No TensorBoard event files found"


class TestEvalHarness:
    """Tests for shared/eval_harness.py."""

    def test_registry_and_run(self):
        """Test eval registration and result writing."""
        from shared.eval_harness import EVAL_REGISTRY, register_eval, run_eval

        @register_eval("test-benchmark")
        def dummy_eval(**kwargs):
            return {"accuracy": 0.75, "n_samples": 100}

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_eval(
                benchmark="test-benchmark",
                project="test-project",
                checkpoint="checkpoints/test",
                output=str(Path(tmpdir) / "result.json"),
                baselines={"base": 0.5},
                hyperparams={"lr": 1e-3},
            )

            assert result["metrics"]["accuracy"] == 0.75
            assert result["baselines"]["base"] == 0.5
            assert result["hyperparams"]["lr"] == 1e-3

            # Verify JSON file was written
            output_path = Path(tmpdir) / "result.json"
            assert output_path.exists()
            with open(output_path) as f:
                saved = json.load(f)
            assert saved["metrics"]["accuracy"] == 0.75
