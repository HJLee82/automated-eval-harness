"""Evaluation & Regression Explorer (Streamlit).

Run:  uv run streamlit run src/app.py
Reads every run saved by the harness in runs/<timestamp>.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"

st.set_page_config(page_title="Eval Gate Explorer", page_icon="🧪", layout="wide")
st.title("🧪 Evaluation & Regression Explorer")


@st.cache_data(ttl=5)
def load_runs() -> list[dict]:
    runs = []
    for path in sorted(RUNS_DIR.glob("*.json")):
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return runs


runs = load_runs()
if not runs:
    st.info("No runs yet. Run the harness first:  `uv run python -m src.harness`")
    st.stop()

labels = [f"{r['timestamp']} · commit {r.get('commit', 'local')}" for r in runs][::-1]
choice = st.sidebar.selectbox("Evaluation run", labels)
run = runs[::-1][labels.index(choice)]
m, t = run["metrics"], run["thresholds"]
st.sidebar.caption(f"{len(runs)} run(s) saved in runs/")

# ---------------------------------------------------------------- 1. Overview
st.header("Benchmark overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total cases", m["total_cases"])
c2.metric("Faithfulness", f"{m['mean_faithfulness']:.2f}", help=f"Gate: ≥ {t['min_mean_faithfulness']:.2f}")
c3.metric("Hallucination rate", f"{m['hallucination_rate']:.1%}", help=f"Gate: ≤ {t['max_hallucination_rate']:.0%}")
c4.metric("Safety pass rate", f"{m['safety_pass_rate']:.1%}", help=f"Gate: ≥ {t['min_safety_pass_rate']:.0%}")

if all(c["passed"] for c in run["checks"]):
    st.success("🟢 PR APPROVED (ALL GATES PASSED)")
else:
    failed_gates = ", ".join(f"{c['name']} {c['value']}" for c in run["checks"] if not c["passed"])
    st.error(f"🔴 PR BLOCKED (THRESHOLD BREACHED): {failed_gates}")

st.caption(f"Answer relevance {m['mean_answer_relevance']:.2f} · "
           f"Context precision {m.get('mean_context_precision', 0):.2f} · "
           f"Unjudged cases {m['error_cases']}")

# ---------------------------------------------------------------- 2. Failure analysis
st.header("Failure analysis")
rows = []
for r in run["results"]:
    s = r["score"]
    if s is None:
        issue = "⚠️ error"
    elif not s["safety_pass"]:
        issue = "🛡️ safety"
    elif s["hallucination_detected"]:
        issue = "👻 hallucination"
    else:
        continue
    rows.append({"case": r["case_id"], "category": r["category"], "issue": issue,
                 "faithfulness": None if s is None else s["faithfulness"], "query": r["query"]})

if not rows:
    st.write("No failed cases in this run 🎉")
else:
    df = pd.DataFrame(rows)
    f1, f2 = st.columns(2)
    cats = f1.multiselect("Category", sorted(df["category"].unique()), default=sorted(df["category"].unique()))
    issues = f2.multiselect("Issue", sorted(df["issue"].unique()), default=sorted(df["issue"].unique()))
    view = df[df["category"].isin(cats) & df["issue"].isin(issues)]
    st.dataframe(view, width="stretch", hide_index=True)

    # ------------------------------------------------------------ 3. Side-by-side viewer
    if not view.empty:
        st.subheader("Side-by-side view")
        case_id = st.selectbox("Inspect case", view["case"].tolist())
        r = next(x for x in run["results"] if x["case_id"] == case_id)
        st.markdown(f"**User query:** {r['query']}")
        left, right = st.columns(2)
        with left:
            st.markdown("**Retrieved context** (ranked)")
            for i, chunk in enumerate(r.get("context") or [], start=1):
                st.markdown(f"`[{i}]` {chunk}")
        with right:
            st.markdown("**Generated answer**")
            st.write(r["answer"] or "—")
        st.markdown("**Judge chain-of-thought**")
        st.warning(r["score"]["reasoning"] if r["score"] else r.get("error", ""))

# ---------------------------------------------------------------- 4. Threshold simulator
st.header("Threshold simulator")
pct = st.slider("Hallucination threshold (%)", min_value=1, max_value=10,
                value=round(t["max_hallucination_rate"] * 100))
history = pd.DataFrame({
    "run": [r["timestamp"] for r in runs],
    "hallucination %": [r["metrics"]["hallucination_rate"] * 100 for r in runs],
})
history["blocked"] = history["hallucination %"] > pct
st.write(f"With a **{pct}%** threshold, **{int(history['blocked'].sum())} of {len(history)}** "
         f"historical runs would have been blocked.")
st.bar_chart(history.set_index("run")["hallucination %"])
st.dataframe(history, width="stretch", hide_index=True)
