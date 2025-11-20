"""
projects/d1-code-agent-grpo/src/code_env.py — Sandboxed Python test runner.

CRITICAL: Never exec() in-process. Always use subprocess with timeout.
"""

import subprocess
import tempfile
from pathlib import Path


def run_tests(solution_code: str, test_cases: list[str], timeout_sec: int = 5) -> dict:
    """
    Run test cases against solution code in a sandboxed subprocess.

    Args:
        solution_code: Python solution code.
        test_cases: List of test code strings.
        timeout_sec: Timeout per test run.

    Returns:
        Dict with passed, total, stderr, traceback.
    """
    # Create a temporary file with solution + tests
    test_script = solution_code + "\n\n" + "\n".join(test_cases)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(test_script)
        f.flush()
        script_path = f.name

    try:
        result = subprocess.run(
            ["python3", script_path],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )

        passed = result.returncode == 0
        stderr = result.stderr[:500] if result.stderr else ""

        return {
            "passed": passed,
            "total": len(test_cases),
            "stderr": stderr,
            "traceback": stderr,
        }
    except subprocess.TimeoutExpired:
        return {
            "passed": False,
            "total": len(test_cases),
            "stderr": f"Timeout after {timeout_sec}s",
            "traceback": f"Timeout after {timeout_sec}s",
        }
    finally:
        Path(script_path).unlink(missing_ok=True)


def extract_code(generation: str) -> str | None:
    """Extract first ```python block from generation."""
    import re
    match = re.search(r"```python\n(.*?)\n```", generation, re.DOTALL)
    if match:
        return match.group(1)
    # Fallback: try without python tag
    match = re.search(r"```\n(.*?)\n```", generation, re.DOTALL)
    if match:
        return match.group(1)
    return None
