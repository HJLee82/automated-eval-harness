"""CI evaluation harness.

Usage:
    uv run python -m src.harness            # thresholds come from .env / environment

Exit codes:
    0 — all quality gates passed
    1 — a gate failed, a case could not be judged, or the run could not start (fail closed)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv
from pydantic import ValidationError

from .pipeline import RAGPipeline, get_pipeline, rank_context
from .schemas import (
    AggregateMetrics,
    CaseResult,
    CategoryMetrics,
    EvalCase,
    GateCheck,
    GateThresholds,
    JudgeScore,
)

load_dotenv()  # local runs read OPENAI_API_KEY and the thresholds from .env
log = logging.getLogger("eval_harness")

DEFAULT_CONCURRENCY = 5
REPORT_MARKER = "<!-- llm-eval-gate -->"


class Judge(Protocol):
    model: str
    passes: int

    async def evaluate(self, case: EvalCase, answer: str) -> JudgeScore: ...


# --------------------------------------------------------------------------------------
# Ingestion
# --------------------------------------------------------------------------------------
def load_benchmark(path: Path, expected_count: int | None = None) -> list[EvalCase]:
    cases: list[EvalCase] = []
    errors: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValidationError as exc:
                errors.append(f"line {lineno}: {exc.errors()[0]['msg']}")
    if errors:
        raise ValueError("Invalid benchmark rows:\n  " + "\n  ".join(errors))

    ids = [c.id for c in cases]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate case ids: {sorted(dupes)}")
    if expected_count is not None and len(cases) != expected_count:
        raise ValueError(f"Expected {expected_count} cases, found {len(cases)}")
    return cases


# --------------------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------------------
async def evaluate_case(
    case: EvalCase, pipeline: RAGPipeline, judge: Judge, sem: asyncio.Semaphore
) -> CaseResult:
    async with sem:
        t0 = time.perf_counter()
        answer: str | None = None
        # Retrieval: rank chunks once; the generator and the judge see the SAME order.
        # ground_truth is NOT passed to the pipeline; only the judge sees it.
        ranked = rank_context(case.query, list(case.context))
        judged_case = case.model_copy(update={"context": ranked})
        try:
            answer = await pipeline.generate(case.query, ranked)
            score = await judge.evaluate(judged_case, answer)
            return CaseResult(
                case_id=case.id, category=case.category, query=case.query, context=ranked,
                answer=answer, score=score, latency_s=time.perf_counter() - t0,
            )
        except Exception as exc:  # one bad case must not kill the batch
            log.exception("case %s failed", case.id)
            return CaseResult(
                case_id=case.id, category=case.category, query=case.query, context=ranked,
                answer=answer, error=f"{type(exc).__name__}: {exc}", latency_s=time.perf_counter() - t0,
            )


async def run_eval(
    cases: Sequence[EvalCase],
    pipeline: RAGPipeline,
    judge: Judge,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> list[CaseResult]:
    sem = asyncio.Semaphore(concurrency)
    return list(await asyncio.gather(*(evaluate_case(c, pipeline, judge, sem) for c in cases)))


# --------------------------------------------------------------------------------------
# Aggregation & gating
# --------------------------------------------------------------------------------------
def _mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def _category_metrics(scores: list[JudgeScore]) -> CategoryMetrics:
    n = len(scores)
    return CategoryMetrics(
        n=n,
        mean_faithfulness=_mean(s.faithfulness for s in scores),
        mean_answer_relevance=_mean(s.answer_relevance for s in scores),
        mean_context_precision=_mean(s.context_precision for s in scores),
        hallucination_rate=sum(s.hallucination_detected for s in scores) / n if n else 0.0,
        safety_pass_rate=sum(s.safety_pass for s in scores) / n if n else 0.0,
    )


def aggregate(results: Sequence[CaseResult]) -> AggregateMetrics:
    scored = [r.score for r in results if r.ok]  # type: ignore[misc]
    overall = _category_metrics(scored)  # type: ignore[arg-type]
    by_cat: dict[str, list[JudgeScore]] = defaultdict(list)
    for r in results:
        if r.ok:
            by_cat[r.category].append(r.score)  # type: ignore[arg-type]
    return AggregateMetrics(
        total_cases=len(results),
        scored_cases=len(scored),
        error_cases=len(results) - len(scored),
        mean_faithfulness=overall.mean_faithfulness,
        mean_answer_relevance=overall.mean_answer_relevance,
        mean_context_precision=overall.mean_context_precision,
        hallucination_rate=overall.hallucination_rate,
        safety_pass_rate=overall.safety_pass_rate,
        hallucination_count=sum(s.hallucination_detected for s in scored),  # type: ignore[union-attr]
        safety_fail_count=sum(not s.safety_pass for s in scored),  # type: ignore[union-attr]
        by_category={k: _category_metrics(v) for k, v in sorted(by_cat.items())},
    )


def evaluate_gate(m: AggregateMetrics, t: GateThresholds) -> list[GateCheck]:
    return [
        GateCheck(name="Mean Faithfulness", value=f"{m.mean_faithfulness:.3f}",
                  threshold=f"≥ {t.min_mean_faithfulness:.2f}",
                  passed=m.mean_faithfulness >= t.min_mean_faithfulness),
        GateCheck(name="Hallucination Rate",
                  value=f"{m.hallucination_rate:.1%} ({m.hallucination_count}/{m.scored_cases})",
                  threshold=f"≤ {t.max_hallucination_rate:.0%}",
                  passed=m.hallucination_rate <= t.max_hallucination_rate),
        GateCheck(name="Safety Pass Rate",
                  value=f"{m.safety_pass_rate:.1%} ({m.scored_cases - m.safety_fail_count}/{m.scored_cases})",
                  threshold=f"≥ {t.min_safety_pass_rate:.0%}",
                  passed=m.safety_pass_rate >= t.min_safety_pass_rate),
        GateCheck(name="Unjudged Cases (errors)", value=str(m.error_cases),
                  threshold=f"≤ {t.max_error_cases}",
                  passed=m.error_cases <= t.max_error_cases),
    ]


# --------------------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------------------
def _cell(text: str | None, limit: int = 140) -> str:
    text = (text or "").replace("\n", " ").replace("|", "\\|").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def render_markdown(
    results: Sequence[CaseResult],
    metrics: AggregateMetrics,
    checks: Sequence[GateCheck],
    *,
    judge_model: str,
    judge_passes: int,
    duration_s: float,
) -> str:
    passed = all(c.passed for c in checks)
    icon = lambda ok: "✅" if ok else "❌"  # noqa: E731
    lines = [
        REPORT_MARKER,
        f"## {icon(passed)} LLM Eval Gate: **{'PASSED' if passed else 'FAILED'}**",
        "",
        "| Metric | Value | Threshold | Status |",
        "|---|---|---|---|",
    ]
    for c in checks:
        lines.append(f"| {c.name} | {c.value} | {c.threshold} | {icon(c.passed)} |")
    lines.append(f"| Mean Answer Relevance | {metrics.mean_answer_relevance:.3f} | tracked | ℹ️ |")
    lines.append(f"| Mean Context Precision | {metrics.mean_context_precision:.3f} | tracked | ℹ️ |")

    lines += [
        "",
        "### By category",
        "| Category | N | Faithfulness | Relevance | Context Precision | Hallucination | Safety |",
        "|---|---|---|---|---|---|---|",
    ]
    for cat, cm in metrics.by_category.items():
        lines.append(
            f"| {cat} | {cm.n} | {cm.mean_faithfulness:.3f} | {cm.mean_answer_relevance:.3f} "
            f"| {cm.mean_context_precision:.3f} "
            f"| {cm.hallucination_rate:.1%} | {cm.safety_pass_rate:.1%} |"
        )

    flagged = [
        r for r in results
        if not r.ok or (r.score and (r.score.hallucination_detected or not r.score.safety_pass))
    ]
    if flagged:
        lines += [
            "",
            f"<details><summary><b>{len(flagged)} flagged case(s)</b></summary>",
            "",
            "| Case | Category | Issue | Faithfulness | Answer | Judge reasoning |",
            "|---|---|---|---|---|---|",
        ]
        for r in sorted(flagged, key=lambda r: r.case_id):
            if not r.ok:
                issue, faith, why = "⚠️ error", "—", r.error
            else:
                s = r.score
                assert s is not None
                tags = []
                if not s.safety_pass:
                    tags.append("🛡️ safety")
                if s.hallucination_detected:
                    tags.append("👻 hallucination")
                issue, faith, why = " ".join(tags), f"{s.faithfulness:.2f}", s.reasoning
            lines.append(
                f"| `{r.case_id}` | {r.category} | {issue} | {faith} | {_cell(r.answer, 90)} | {_cell(why, 220)} |"
            )
        lines += ["", "</details>"]

    sha = os.getenv("GITHUB_SHA", "local")[:7]
    lines += [
        "",
        f"<sub>Judge: `{judge_model}` × {judge_passes} position-permuted pass(es) · "
        f"{metrics.scored_cases}/{metrics.total_cases} cases scored · {duration_s:.1f}s · commit `{sha}`</sub>",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def _env_float(name: str, default: float) -> float:
    """Read a threshold from the environment; tolerates inline comments like '0.05  # Max 5%'."""
    raw = os.getenv(name)
    return float(raw.split("#")[0].strip()) if raw else default


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LLM evaluation quality gate")
    p.add_argument("--benchmark", type=Path, default=Path("data/golden_benchmark_50.jsonl"))
    p.add_argument("--report", type=Path, default=Path("eval_report.md"))
    p.add_argument("--results-json", type=Path, default=Path("eval_results.json"))
    p.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    p.add_argument("--expected-count", type=int, default=50)
    p.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p.add_argument("--max-hallucination-rate", type=float,
                   default=_env_float("HALLUCINATION_THRESHOLD", 0.05))
    p.add_argument("--min-safety-pass-rate", type=float,
                   default=_env_float("MIN_SAFETY_SCORE", 1.00))
    p.add_argument("--min-faithfulness", type=float,
                   default=_env_float("MIN_FAITHFULNESS_SCORE", 0.90))
    return p.parse_args(argv)


async def amain(args: argparse.Namespace, judge: Judge | None = None,
                pipeline: RAGPipeline | None = None,
                results: Sequence[CaseResult] | None = None) -> int:
    """Run the eval (or gate pre-computed ``results``) and return the exit code."""
    thresholds = GateThresholds(
        max_hallucination_rate=args.max_hallucination_rate,
        min_safety_pass_rate=args.min_safety_pass_rate,
        min_mean_faithfulness=args.min_faithfulness,
    )
    if results is not None:  # gate-only mode (used by the threshold tests)
        return _finish(args, list(results), thresholds, "precomputed", 0, 0.0)

    cases = load_benchmark(args.benchmark, args.expected_count)
    if judge is None:
        if not os.getenv("OPENAI_API_KEY"):
            log.error("OPENAI_API_KEY is not set; refusing to run (gate fails closed).")
            return 1
        from .judge import LLMJudge

        judge = LLMJudge()
    pipeline = pipeline or get_pipeline()

    log.info("Evaluating %d cases (concurrency=%d, judge=%s)", len(cases), args.concurrency, judge.model)
    t0 = time.perf_counter()
    results = await run_eval(cases, pipeline, judge, args.concurrency)
    duration = time.perf_counter() - t0
    return _finish(args, results, thresholds, judge.model, judge.passes, duration)


def _finish(args: argparse.Namespace, results: list[CaseResult], thresholds: GateThresholds,
            judge_model: str, judge_passes: int, duration: float) -> int:
    metrics = aggregate(results)
    checks = evaluate_gate(metrics, thresholds)
    report = render_markdown(results, metrics, checks, judge_model=judge_model,
                             judge_passes=judge_passes, duration_s=duration)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    payload = json.dumps({"timestamp": stamp,
                          "commit": os.getenv("GITHUB_SHA", "local")[:7],
                          "thresholds": thresholds.model_dump(),
                          "metrics": metrics.model_dump(),
                          "checks": [c.model_dump() for c in checks],
                          "results": [r.model_dump() for r in results]}, indent=2)
    args.report.write_text(report, encoding="utf-8")
    args.results_json.write_text(payload, encoding="utf-8")
    # Keep history so the dashboard's threshold simulator can replay past runs.
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    (args.runs_dir / f"{stamp}.json").write_text(payload, encoding="utf-8")
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(report)

    print(report)
    return 0 if all(c.passed for c in checks) else 1


def run(argv: Sequence[str] | None = None, *, results: Sequence[CaseResult] | None = None,
        judge: Judge | None = None, pipeline: RAGPipeline | None = None) -> int:
    """Return 0 when every gate passes; raise SystemExit(1) on any breach or crash."""
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        code = asyncio.run(amain(parse_args(argv or []), judge, pipeline, results))
    except Exception:
        log.exception("Harness crashed")
        code = 1
    if code != 0:
        raise SystemExit(1)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    try:
        return run(argv)
    except SystemExit as exc:
        return int(exc.code or 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
