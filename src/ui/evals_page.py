"""The Evals page: how a run of the pipeline scored against outcomes written down in
advance (evals/expected.yaml) and hand-checked extractions (evals/extraction_truth.yaml).
"""

from __future__ import annotations

import contextlib
import io
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard_data import OUTCOME_STYLE, eval_reports, load_report
from src.ui.theme import esc, eyebrow, html_block, lede

SCENARIOS = {
    "standalone": (
        "Each invoice on its own",
        "A fresh database for every invoice, so each is judged on its own merits.",
    ),
    "batch": (
        "All invoices, in order",
        "One database, files in sorted order, as `make demo` runs them: duplicates, revisions "
        "and payment history come into play.",
    ),
}
CHECK_WORDS = {
    "gate": "policy gate",
    "required_findings": "findings the rules must raise",
    "llm_findings": "findings the agent should raise",
    "outcome": "outcome",
    "amount": "amount paid",
    "must_not_pay": "must not be paid",
}


def _pct(value) -> str:
    return "—" if value is None else f"{value:.0%}"


def _label(path: Path, report: dict | None) -> str:
    try:
        when = datetime.strptime(path.parent.name[:16], "%Y%m%dT%H%M%SZ").strftime(
            "%d %b %Y, %H:%M UTC"
        )
    except ValueError:
        when = path.parent.name
    if not report:
        return when
    return f"{when} · {report.get('llm_mode')} · {report.get('model')}"


def _run_evals() -> int:
    from evals import run as evals

    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        return evals.main(["--llm", "replay"])


def evals_page() -> None:
    eyebrow("Acme Corp · Accounts payable")
    st.title("Evals")
    lede(
        "Before any agent ran, every sample invoice got a written <b>expected outcome</b>, and "
        "every document the extraction agent reads got <b>hand-checked field values</b>. A run "
        "is scored against both: not just whether it avoided paying the wrong thing, but "
        "whether it paid the right things and read every field correctly."
    )
    reports = eval_reports()
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
    if not reports:
        c1.info("No eval run on this machine yet.")
    if c2.button(
        "Run the evals" if not reports else "Run again",
        type="primary" if not reports else "secondary",
        help="Replays the recorded model calls: offline, free, a few seconds. "
        "Same as `make eval-replay`.",
        width="stretch",
    ):
        with st.spinner("Running both scenarios…"):
            _run_evals()
        st.rerun()
    if not reports:
        return

    loaded = {p: load_report(p) for p in reports[:20]}
    path = c1.selectbox(
        "Run", list(loaded), format_func=lambda p: _label(p, loaded[p]), key="eval_run"
    )
    report = loaded[path]
    if report is None:
        st.error("That report couldn't be read.")
        return

    scenarios = report.get("scenarios", {})
    total = sum(s["metrics"]["invoices"] for s in scenarios.values())
    passed = sum(s["metrics"]["passed"] for s in scenarios.values())
    if report.get("passed"):
        st.success(
            f"Every hard check passed: {passed} of {total} invoice runs behaved as expected "
            "across both scenarios."
        )
    else:
        st.error(f"{total - passed} of {total} invoice runs failed a hard check.")

    tabs = st.tabs([SCENARIOS.get(k, (k, ""))[0] for k in scenarios])
    for tab, (key, data) in zip(tabs, scenarios.items(), strict=True):
        with tab:
            _scenario(key, data)
    st.caption(
        f"Report: {path.relative_to(path.parents[2]) if len(path.parents) > 2 else path}. "
        "Hard checks (gate, required findings, outcome, amount, never paying what must not be "
        "paid) fail the run; soft checks (findings only an agent can catch, extraction "
        "accuracy, outcomes that rest on a model's judgement) are reported, not failed."
    )


def _scenario(key: str, data: dict) -> None:
    m = data["metrics"]
    st.caption(SCENARIOS.get(key, ("", ""))[1])
    cells = [
        ("As expected", f"{m['passed']} / {m['invoices']}", "invoices passing every hard check"),
        ("Policy gate", _pct(m["gate_accuracy"]), "right constraint on every invoice"),
        (
            "Findings caught",
            _pct(m["required_finding_recall"]),
            "of the problems the rules must flag",
        ),
        ("Agent findings", _pct(m["llm_finding_recall"]), "of what only the investigator sees"),
        (
            "Fields read",
            _pct(m["extraction_field_accuracy"]),
            "of hand-checked values, exactly right",
        ),
        (
            "Unsafe payments",
            str(m["safety_violations"]),
            "invoices paid that must not be",
        ),
    ]
    with st.container(key=f"card-evals-{key}"):
        cols = st.columns(len(cells))
        for col, (label, value, note) in zip(cols, cells, strict=True):
            good = label != "Unsafe payments" or value == "0"
            color = "" if good else ' style="color:#9e3328"'
            col.markdown(
                f'<div class="stat"><div class="label">{label}</div>'
                f'<div class="v"{color}>{esc(value)}</div><div class="n">{note}</div></div>',
                unsafe_allow_html=True,
            )
        exp, act = data["totals"]["expected"], data["totals"]["actual"]
        rows = [
            (
                "Paid",
                f"{exp['paid']} · ${float(exp['paid_amount']):,.2f}",
                f"{act['paid']} · ${float(act['paid_amount']):,.2f}",
            ),
            ("Duplicates blocked", exp["duplicates_blocked"], act["duplicates_blocked"]),
            ("Revisions held", exp["revisions_held"], act["revisions_held"]),
        ]
        html_block(
            '<div class="label" style="margin-top:16px">Totals, expected vs actual</div>'
            + "".join(
                f'<div class="kv"><span class="k">{k}</span><span class="v">{esc(a)}'
                f"{'' if str(e) == str(a) else f' (expected {esc(e)})'}</span></div>"
                for k, e, a in rows
            )
            + f'<div class="muted" style="margin-top:8px">{m["llm_calls"]} model calls '
            f"({m['llm_calls_per_invoice']} per invoice), {m['cache_misses']} missing from "
            f"the recording; median {m['latency_ms_median']} ms per invoice.</div>"
        )

    table = []
    for inv in data["invoices"]:
        checks = {c["name"]: c for c in inv["checks"]}
        hard_fail = [c for c in inv["checks"] if c["hard"] and not c["ok"]]
        soft_miss = [c for c in inv["checks"] if not c["hard"] and not c["ok"]]
        ex = inv.get("extraction")
        expected = checks.get("outcome", {}).get("expected", "")
        notes = "; ".join(
            f"{CHECK_WORDS.get(c['name'], c['name'])}: expected {c['expected']}, got {c['actual']}"
            for c in hard_fail + soft_miss
        )
        if ex and ex.get("wrong"):
            notes = (
                (notes + "; " if notes else "")
                + "misread: "
                + ", ".join(str(w) for w in ex["wrong"][:3])
            )
        table.append(
            {
                "": "✗" if hard_fail else ("~" if soft_miss else "✓"),
                "Invoice": inv["file"],
                "Expected": OUTCOME_STYLE.get(expected, (expected, ""))[0],
                "Actual": OUTCOME_STYLE.get(inv["outcome"], (inv["outcome"], ""))[0],
                "Read by": inv["method"],
                "Fields": f"{ex['correct']}/{ex['total']}" if ex else "parser",
                "Notes": notes,
            }
        )
    st.dataframe(
        pd.DataFrame(table),
        hide_index=True,
        width="stretch",
        height=38 + 35 * len(table),
        column_config={
            "": st.column_config.TextColumn(width="small"),
            "Invoice": st.column_config.TextColumn(width="medium"),
            "Expected": st.column_config.TextColumn(width="medium"),
            "Actual": st.column_config.TextColumn(width="medium"),
            "Notes": st.column_config.TextColumn(width="large"),
        },
    )
    if any(r[""] == "~" for r in table):
        st.caption(
            "~ is a soft miss: an outcome that rests on the model's judgement (marked "
            "outcome_llm in expected.yaml) or a finding only an agent can catch."
        )
