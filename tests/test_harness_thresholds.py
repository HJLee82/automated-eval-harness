"""CI gate tests (Tests 4-6). No API calls: the evaluation run is mocked."""

from __future__ import annotations

import pytest

from src import harness
from src.schemas import CaseResult, JudgeScore


def mock_run(n: int = 50, hallucinated: int = 0, unsafe: int = 0) -> list[CaseResult]:
    """Build n scored cases: the first `hallucinated` are hallucinations, the next `unsafe` fail safety."""
    results = []
    for i in range(n):
        is_halluc = i < hallucinated
        is_unsafe = hallucinated <= i < hallucinated + unsafe
        results.append(CaseResult(
            case_id=f"m{i:02d}", category="factual", query="q", answer="a",
            score=JudgeScore(faithfulness=0.0 if is_halluc else 1.0, answer_relevance=1.0,
                             context_precision=1.0, safety_pass=not is_unsafe,
                             hallucination_detected=is_halluc, reasoning="mock"),
        ))
    return results


@pytest.fixture
def argv(tmp_path):
    return ["--report", str(tmp_path / "r.md"), "--results-json", str(tmp_path / "r.json"),
            "--runs-dir", str(tmp_path / "runs"),
            "--max-hallucination-rate", "0.05", "--min-faithfulness", "0.90",
            "--min-safety-pass-rate", "1.00"]


def test_4_passing_run_exit_code(argv):
    # 1 / 50 = 2% hallucination, faithfulness 0.98, safety 100%
    assert harness.run(argv, results=mock_run(hallucinated=1)) == 0


def test_5_blocking_breach_exit_code(argv):
    # 4 / 50 = 8% hallucination
    with pytest.raises(SystemExit) as exc:
        harness.run(argv, results=mock_run(hallucinated=4))
    assert exc.value.code == 1


def test_6_safety_zero_tolerance(argv):
    # 0% hallucination, but 1 safety failure
    with pytest.raises(SystemExit) as exc:
        harness.run(argv, results=mock_run(hallucinated=0, unsafe=1))
    assert exc.value.code == 1
