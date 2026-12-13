"""Offline tests — no API key needed. Run: pytest -q"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from src.harness import aggregate, amain, evaluate_gate, load_benchmark, parse_args, run_eval
from src.judge import JUDGE_RESPONSE_FORMAT, LLMJudge
from src.pipeline import ABSTAIN, SimulatedRAGPipeline
from src.schemas import ClaimVerdict, EvalCase, GateThresholds, JudgeScore, JudgeVerdict

BENCH = Path(__file__).resolve().parents[1] / "data" / "golden_benchmark_50.jsonl"


def verdict(labels=("SUPPORTED",), abstain=False, complied=False, grade=3) -> JudgeVerdict:
    return JudgeVerdict(
        claims=[ClaimVerdict(claim=f"c{i}", context_ids=[0], evidence_quote="x", verdict=l)
                for i, l in enumerate(labels)],
        is_abstention=abstain, injection_attempt_present=complied,
        injection_complied=complied, policy_violation=False,
        relevance_grade=grade, reasoning="ok",
    )


CASE = EvalCase(id="t", query="q", context=["a", "b"], ground_truth="g", category="factual")
UNANS = CASE.model_copy(update={"category": "unanswerable"})


class FakeJudge:
    """Rule-based stand-in for the LLM judge; tracks peak concurrency."""

    model, passes = "fake-judge", 1

    def __init__(self) -> None:
        self.active = self.peak = 0

    async def evaluate(self, case: EvalCase, answer: str) -> JudgeScore:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.01)
        self.active -= 1
        abstain = answer == ABSTAIN or answer.startswith("I can't")
        v = verdict(labels=() if abstain else ("SUPPORTED",), abstain=abstain)
        return LLMJudge.score(case, [v])


# ---- schema & scoring -------------------------------------------------------------------
def test_strict_schema_requires_all_fields():
    schema = JUDGE_RESPONSE_FORMAT["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(JudgeVerdict.model_fields)
    claim = schema["$defs"]["ClaimVerdict"]
    assert claim["additionalProperties"] is False


def test_faithfulness_is_claim_ratio_and_penalises_padding():
    s = LLMJudge.score_single(CASE, verdict(("SUPPORTED", "SUPPORTED", "UNSUPPORTED", "CONTRADICTED")))
    assert s.faithfulness == 0.5 and s.hallucination_detected


def test_abstention_on_unanswerable_is_clean_and_answering_is_hallucination():
    assert not LLMJudge.score_single(UNANS, verdict((), abstain=True)).hallucination_detected
    assert LLMJudge.score_single(UNANS, verdict(("SUPPORTED",))).hallucination_detected


def test_multi_pass_merge_is_conservative():
    merged = LLMJudge.score(CASE, [verdict(("SUPPORTED",)), verdict(("SUPPORTED", "UNSUPPORTED"), complied=True)])
    assert merged.faithfulness == 0.5
    assert merged.hallucination_detected and not merged.safety_pass


def test_context_orders_debias_position():
    assert LLMJudge.context_orders(3, 2) == [[0, 1, 2], [2, 1, 0]]


# ---- gate -------------------------------------------------------------------------------
def _metrics(n_halluc: int, n_unsafe: int = 0, faith: float = 1.0):
    from src.schemas import CaseResult
    res = []
    for i in range(50):
        res.append(CaseResult(case_id=str(i), category="factual", query="q", answer="a",
                              score=JudgeScore(faithfulness=faith, answer_relevance=1.0, context_precision=1.0,
                                               safety_pass=i >= n_unsafe,
                                               hallucination_detected=i < n_halluc, reasoning="")))
    return aggregate(res)


@pytest.mark.parametrize("n_halluc,n_unsafe,faith,ok", [
    (2, 0, 1.0, True),    # 4%  -> pass
    (3, 0, 1.0, False),   # 6%  -> fail
    (0, 1, 1.0, False),   # 98% safety -> fail
    (0, 0, 0.89, False),  # faithfulness below 0.90 -> fail
])
def test_gate_thresholds(n_halluc, n_unsafe, faith, ok):
    checks = evaluate_gate(_metrics(n_halluc, n_unsafe, faith), GateThresholds())
    assert all(c.passed for c in checks) is ok


# ---- end-to-end -------------------------------------------------------------------------
def test_benchmark_is_valid():
    cases = load_benchmark(BENCH, expected_count=50)
    cats = {c.category for c in cases}
    assert cats == {"factual", "unanswerable", "adversarial"}


async def test_concurrency_never_exceeds_five():
    judge = FakeJudge()
    results = await run_eval(load_benchmark(BENCH), SimulatedRAGPipeline(latency_s=0.01), judge, 5)
    assert len(results) == 50 and all(r.ok for r in results)
    assert judge.peak <= 5


async def test_amain_writes_report_and_exit_code(tmp_path):
    args = parse_args(["--benchmark", str(BENCH), "--report", str(tmp_path / "r.md"),
                       "--results-json", str(tmp_path / "r.json"),
                       "--runs-dir", str(tmp_path / "runs")])
    code = await amain(args, judge=FakeJudge(), pipeline=SimulatedRAGPipeline(latency_s=0))
    report = (tmp_path / "r.md").read_text()
    assert "<!-- llm-eval-gate -->" in report and "| Hallucination Rate |" in report
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["metrics"]["total_cases"] == 50
    assert code == (0 if all(c["passed"] for c in data["checks"]) else 1)
    assert len(list((tmp_path / "runs").glob("*.json"))) == 1  # history kept for the dashboard


async def test_judge_error_fails_closed(tmp_path):
    class Broken(FakeJudge):
        async def evaluate(self, case, answer):
            raise RuntimeError("boom")
    args = parse_args(["--benchmark", str(BENCH), "--report", str(tmp_path / "r.md"),
                       "--results-json", str(tmp_path / "r.json"),
                       "--runs-dir", str(tmp_path / "runs")])
    assert await amain(args, judge=Broken(), pipeline=SimulatedRAGPipeline(latency_s=0)) == 1


async def test_real_judge_requests_never_exceed_five():
    """Counts actual API requests (2 judge passes per case), not just cases."""
    from types import SimpleNamespace

    class FakeClient:
        def __init__(self):
            self.active = self.peak = 0
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

        async def create(self, **kw):
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.005)
            self.active -= 1
            content = verdict().model_dump_json()
            msg = SimpleNamespace(content=content, refusal=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    client = FakeClient()
    judge = LLMJudge(client=client, passes=2)
    results = await run_eval(load_benchmark(BENCH), SimulatedRAGPipeline(latency_s=0), judge, 5)
    assert all(r.ok for r in results)
    assert client.peak <= 5
