"""The dashboard's pages: Inbox, one invoice's case, and Process."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import streamlit as st

from src.checks import title
from src.config import Policy
from src.dashboard_data import (
    INVOICE_DIR,
    OUTCOME_STYLE,
    connect_readonly,
    detail,
    has_history,
    inbox,
    kpis,
    steps,
)
from src.db import connect, init_db
from src.pipeline import list_invoices
from src.review import ReviewError, load_case, queue, resolve
from src.runner import model_info, run_files, save_upload
from src.ui.components import (
    BLOCKING,
    checklist_html,
    essentials_html,
    findings_html,
    money,
    outcome_tag,
    rail,
    render_audit,
    render_document,
    share_bar,
    status_label,
    summary_strip,
    timeline_html,
)
from src.ui.theme import esc, eyebrow, html_block, lede, tag

RUN_COMMAND = "python main.py --invoice_dir=data/invoices --reset"


@dataclass
class Ctx:
    db_path: str
    policy: Policy
    reviewer: str
    pages: dict[str, Any]  # page name -> st.Page, for links between pages


def _ro(ctx: Ctx):
    """A read-only connection, or None if there's nothing to show yet."""
    if not Path(ctx.db_path).is_file():
        return None
    conn = connect_readonly(ctx.db_path)
    if not has_history(conn):
        conn.close()
        return None
    return conn


def _flash() -> None:
    msg = st.session_state.pop("flash", None)
    if msg:
        kind, text = msg
        (st.success if kind == "ok" else st.warning)(text)


def _open(ctx: Ctx, submission_id: int) -> None:
    st.switch_page(ctx.pages["case"], query_params={"id": str(submission_id)})


def queue_ids(ctx: Ctx) -> list[int]:
    if not Path(ctx.db_path).is_file():
        return []
    conn = connect_readonly(ctx.db_path)
    try:
        return queue(conn) if has_history(conn) else []
    finally:
        conn.close()


# ---------- Inbox ----------


def inbox_page(ctx: Ctx) -> None:
    eyebrow("Acme Corp · Accounts payable")
    st.title("Inbox")
    _flash()
    conn = _ro(ctx)
    if conn is None:
        lede("<b>No invoices yet.</b> Run the sample invoices through the desk to fill it.")
        st.page_link(ctx.pages["process"], label="Process the samples →", icon="▶️")
        st.caption(f"Or from a terminal: `{RUN_COMMAND}`")
        return
    rows = inbox(conn)
    waiting_ids = queue(conn)
    k = kpis(rows)
    if waiting_ids:
        n = len(waiting_ids)
        lede(
            f"<b>{n} invoice{'s need' if n != 1 else ' needs'} your decision.</b> The agents "
            f"handled the other {k['processed'] - n}: {k['paid']} paid, {k['stopped']} stopped, "
            f"{k['duplicates']} duplicate{'s' if k['duplicates'] != 1 else ''} caught."
        )
    else:
        lede(f"<b>Your queue is clear.</b> The agents decided all {k['processed']} invoices.")

    with st.container(key="card-kpis"):
        cols = st.columns(5)
        stats = [
            ("Paid", money(k["paid_amount"]), f"{k['paid']} invoices"),
            ("On hold", money(k["held_amount"]), f"{k['held']} invoices"),
            ("Stopped", money(k["stopped_amount"]), f"{k['stopped']} rejected or returned"),
            ("Duplicates", str(k["duplicates"]), "caught, never paid"),
            ("Hands-off", f"{k['automated_pct']:.0%}", "decided without a person"),
        ]
        for col, (label, value, note) in zip(cols, stats, strict=True):
            col.markdown(
                f'<div class="stat"><div class="label">{label}</div><div class="v">{value}</div>'
                f'<div class="n">{note}</div></div>',
                unsafe_allow_html=True,
            )
        html_block(share_bar(rows))

    by_id = {r["id"]: r for r in rows}
    if waiting_ids:
        st.markdown("### Needs your decision")
        for sid in waiting_ids:
            _row(ctx, by_id[sid], conn, waiting=True)

    st.markdown("### Handled by the agents")
    groups = {
        "All": None,
        "Paid": {"PAID"},
        "Stopped": {"REJECTED", "RETURNED_TO_VENDOR"},
        "Duplicates": {"DUPLICATE_BLOCKED"},
        "Reviewed by you": None,
    }
    f1, f2 = st.columns([1.5, 1], vertical_alignment="center")
    with f1:
        show = st.segmented_control(
            "Show", list(groups), default="All", key="inbox_show", label_visibility="collapsed"
        )
    with f2:
        query = st.text_input(
            "Search",
            placeholder="Search vendor, invoice, file or reason",
            key="inbox_query",
            label_visibility="collapsed",
        )
    q = (query or "").strip().lower()
    show = show or "All"
    wanted = groups[show]
    done = [
        r
        for r in rows
        if r["id"] not in waiting_ids
        and (wanted is None or r["outcome"] in wanted)
        and (show != "Reviewed by you" or r["reviewed"])
        and (
            not q
            or any(
                q in str(r[f] or "").lower()
                for f in ("vendor", "invoice_number", "file", "findings", "why")
            )
        )
    ]
    if not done:
        st.caption("Nothing matches.")
    for r in done:
        _row(ctx, r, conn, waiting=False)
    conn.close()


def _row(ctx: Ctx, r: dict, conn, *, waiting: bool) -> None:
    with st.container(key=f"row-{r['id']}"):
        c1, c2, c3, c4 = st.columns([2.3, 3, 1.3, 0.9], vertical_alignment="center")
        c1.markdown(
            f"<b>{esc(r['vendor'] or '(no vendor)')}</b><br>"
            f'<span class="muted">{esc(r["invoice_number"] or "—")} · {esc(r["file"])}</span>',
            unsafe_allow_html=True,
        )
        if waiting:
            d = detail(conn, r["id"])
            reasons = [f["title"] for f in d.findings if f["action"] in BLOCKING] if d else []
            tags = "".join(tag(t, "amber") for t in list(dict.fromkeys(reasons))[:2])
            c2.markdown(tags or tag("Held by the VP agent", "amber"), unsafe_allow_html=True)
        else:
            reason = r["why"].split(": ", 1)[-1]
            c2.markdown(
                outcome_tag(r["outcome"]) + f'<span class="muted">{esc(reason)}</span>',
                unsafe_allow_html=True,
            )
        c3.markdown(
            '<div class="money" style="text-align:right;font-size:1.05rem">'
            f"{money(r['total'], r['currency'])}</div>",
            unsafe_allow_html=True,
        )
        label, kind = ("Review", "primary") if waiting else ("Open", "secondary")
        if c4.button(label, key=f"open-{r['id']}", type=kind, width="stretch"):
            _open(ctx, r["id"])


# ---------- One invoice ----------


def case_page(ctx: Ctx) -> None:
    st.page_link(ctx.pages["inbox"], label="Back to the inbox", icon="⬅️")
    _flash()
    raw = st.query_params.get("id")
    conn = _ro(ctx)
    if conn is None or not (raw and raw.isdigit()):
        st.info("Pick an invoice from the inbox.")
        return
    d = detail(conn, int(raw))
    conn.close()
    if d is None:
        st.info("That invoice isn't in this database.")
        return
    render_case(ctx, d)


def render_case(ctx: Ctx, d) -> None:
    inv, sub = d.invoice, d.submission
    method = {"parser": "read by parser", "llm": "read by the extraction agent"}.get(
        sub["extraction_method"] or "", "couldn't be read"
    )
    eyebrow(f"{sub['file']} · {method}")
    st.title(f"{inv.get('invoice_number') or '(no number)'} · {inv.get('vendor_name') or '—'}")
    lede(f"{outcome_tag(sub['outcome'])} <b>{esc(d.headline)}.</b>")
    html_block(rail(steps(d)))

    checks = d.checks(ctx.policy)
    html_block(summary_strip(d))
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        st.markdown("#### Findings")
        with st.container(key=f"card-find-{sub['id']}"):
            passed = sum(c.status == "passed" for c in checks)
            html_block(
                findings_html(d.findings) or '<div class="m">None: every check passed.</div>'
            )
            with st.expander(f"All {len(checks)} checks ({passed} passed)"):
                html_block(checklist_html(checks))

        st.markdown("#### Case file")
        with st.container(key=f"card-tl-{sub['id']}"):
            html_block(timeline_html(d, checks))

    with right:
        if sub["id"] in queue_ids(ctx):
            with st.container(key=f"card-decide-{sub['id']}"):
                decision_panel(ctx, sub["id"], d)
        else:
            with st.container(key=f"card-outcome-{sub['id']}"):
                outcome_panel(d)
        with st.container(key=f"card-essentials-{sub['id']}"):
            html_block(essentials_html(d))

    # Full width: the document and its extracted values side by side need the room.
    with st.expander("The document, next to what was extracted"):
        render_document(d, key="case")
    with st.expander("Audit trail and evidence"):
        render_audit(d)


def outcome_panel(d) -> None:
    sub, dec, p = d.submission, d.decision, d.payment
    html_block(f'<div class="label">Outcome</div>{outcome_tag(sub["outcome"])}')
    if sub["outcome"] == "PAID" and p:
        when = (p["completed_at"] or p["created_at"])[:16].replace("T", " ")
        html_block(
            '<div class="hero-amount" style="font-size:1.8rem;margin-top:8px">'
            f'{money(p["amount"])}</div><div class="muted">paid to {esc(p["vendor"])}, '
            f"{when}</div>"
        )
    elif dec and dec.get("vendor_message") and sub["outcome"] == "RETURNED_TO_VENDOR":
        st.markdown("**Message to the vendor**")
        st.write(dec["vendor_message"])
    elif dec and dec.get("recommended_action"):
        st.markdown("**Next step**")
        st.write(dec["recommended_action"])
    if d.reviews:
        last = d.reviews[-1]
        st.caption(f"Last reviewed by {last['reviewer']}: {last['reasoning']}")


NOTE_HINTS = {
    "non_usd_currency": "Rate source and time, e.g. Treasury rate 1.0800 at 09:00.",
    "stock_exceeded": "Who confirmed the delivery, e.g. Receiving confirmed all units "
    "arrived on 3 Feb.",
    "unknown_item": "Who confirmed the order, e.g. Purchasing confirmed WidgetC is on PO 4411.",
    "revision_of_paid_invoice": "Why the revised amount is owed, e.g. Vendor's credit note "
    "matches the added items.",
    "vendor_identity_change": "Who you spoke to and how, e.g. Called our existing contact "
    "at QuickShip on the number on file.",
    "prompt_injection": "What you checked, e.g. Goods received and prices match the PO.",
}


def decision_panel(ctx: Ctx, submission_id: int, d) -> None:
    rw = connect(ctx.db_path)
    init_db(rw)
    try:
        case = load_case(rw, submission_id, ctx.policy)
        if case is None:
            outcome_panel(d)
            return
        _decision_form(ctx, rw, case, d)
    finally:
        rw.close()


def _decision_form(ctx: Ctx, rw, case, d) -> None:
    inv = case.invoice
    html_block('<div class="label">Your decision</div>')
    if d.decision and d.decision.get("recommended_action"):
        st.caption(f"The VP agent recommends: {d.decision['recommended_action']}")

    fx_rate: Decimal | None = None
    if not case.can_approve:
        st.warning(f"Approving isn't possible: {case.approve_blocked}")
    else:
        if case.currency != "USD":
            fx = st.number_input(
                f"Exchange rate, {case.currency} to USD",
                min_value=0.0,
                value=float(case.fx_rate) if case.fx_rate else None,
                placeholder="No rate on file: enter today's rate",
                step=0.0001,
                format="%.4f",
                help="Prefilled with the reference rate in policy.yaml when there is one. "
                "Rates move, so confirm today's.",
                key=f"fx-{case.submission_id}",
            )
            fx_rate = Decimal(str(round(fx, 6))) if fx else None
        usd = case.usd_amount(fx_rate)
        conv = (
            f" ({money(case.pay_amount, case.currency)} at {fx_rate})"
            if case.currency != "USD" and case.pay_amount is not None
            else ""
        )
        html_block(
            '<div class="muted" style="margin:4px 0 2px">If you approve, this pays</div>'
            f'<div class="hero-amount" style="font-size:1.9rem">{money(usd)}</div>'
            f'<div class="muted">to {esc(inv.vendor_name)}{esc(conv)}</div>'
        )
        if case.pay_explainer:
            st.info(case.pay_explainer)

    options = (["approve"] if case.can_approve else []) + ["reject", "note"]
    words = {"approve": "Approve", "reject": "Reject", "note": "Keep on hold"}
    choice = (
        st.segmented_control(
            "Decision",
            options,
            format_func=words.get,
            default=options[0],
            key=f"decision-{case.submission_id}",
            label_visibility="collapsed",
        )
        or options[0]
    )
    with st.form(f"review-{case.submission_id}", border=False):
        confirmed = []
        if choice == "approve" and case.confirmations:
            st.markdown("**Before paying, confirm:**")
            for i, text in enumerate(case.confirmations):
                if st.checkbox(text, key=f"confirm-{case.submission_id}-{i}"):
                    confirmed.append(text)
        codes = {f["code"] for f in case.reasons}
        hint = next((h for c, h in NOTE_HINTS.items() if c in codes), "Why you're deciding this.")
        note = st.text_area("Note for the audit trail (required)", placeholder=hint, height=90)
        usd = case.usd_amount(fx_rate)
        if choice == "approve":
            verb = "Override and pay" if case.high_risk else "Approve and pay"
            button = f"{verb} {money(usd)}" if usd else verb
        else:
            button = {"reject": "Reject invoice", "note": "Save note, keep on hold"}[choice]
        submitted = st.form_submit_button(button, type="primary", width="stretch")
    if choice == "approve" and case.reasons:
        st.caption(
            "Approving overrides: "
            + "; ".join(dict.fromkeys(title(f["code"]) for f in case.reasons))
            + "."
        )
    if submitted:
        try:
            result = resolve(
                rw,
                case.submission_id,
                choice,
                note=note,
                reviewer=ctx.reviewer,
                policy=ctx.policy,
                fx_rate=fx_rate,
                confirmed=confirmed,
            )
        except ReviewError as e:
            st.error(str(e))
        else:
            ok = result.outcome.value != "ON_HOLD" or choice == "note"
            label = inv.invoice_number or case.file
            st.session_state["flash"] = ("ok" if ok else "warn", f"{label}: {result.message}")
            st.rerun()


# ---------- Process ----------

LIVE_STAGES = [
    ("ingest", "Read"),
    ("validate", "Check"),
    ("approve", "Decide"),
    ("pay", "Pay"),
    ("finalize", "Filed"),
]


PIPELINE = [
    ("Ingest", "parser or extraction agent", ""),
    ("Validate", "rules + investigator agent", ""),
    ("Policy gate", "code sets the limits", "code"),
    ("Approve ⇄ critic", "VP agent + critic", ""),
    ("Pay or log", "idempotent, in code", "code"),
]
PIPELINE_HTML = (
    '<div class="flow">'
    + '<span class="a">→</span>'.join(
        f'<div class="n {cls}"><b>{name}</b><span>{what}</span></div>'
        for name, what, cls in PIPELINE
    )
    + "</div>"
)


def _live_rail(done: list[str]) -> str:
    stages, current = [], False
    for node, label in LIVE_STAGES:
        if node in done:
            stages.append((label, "done"))
        elif node == "approve" and "rejection_log" in done:
            stages.append(("Decide (duplicate)", "skipped"))
        elif node == "pay" and "rejection_log" in done:
            stages.append(("Not paid", "skipped"))
        elif not current:
            stages.append((label, "current"))
            current = True
        else:
            stages.append((label, "pending"))
    return rail(stages)


def _processed_before(db_path: str, data: bytes):
    if not Path(db_path).is_file():
        return None
    conn = connect_readonly(db_path)
    try:
        return conn.execute(
            "SELECT id, outcome, created_at FROM submissions WHERE raw_hash = ? "
            "AND outcome IS NOT NULL ORDER BY id DESC LIMIT 1",
            (hashlib.sha256(data).hexdigest(),),
        ).fetchone()
    except Exception:
        return None
    finally:
        conn.close()


def process_page(ctx: Ctx) -> None:
    eyebrow("Acme Corp · Accounts payable")
    st.title("Process invoices")
    _flash()
    lede(
        "Each invoice runs through one LangGraph pipeline. Agents read and judge; code sets "
        "the limits and moves the money. Anything that needs judgement waits in your inbox."
    )
    html_block(PIPELINE_HTML)
    info = model_info()
    samples = list_invoices(INVOICE_DIR)

    if _ro(ctx) is None:
        with st.container(key="card-start"):
            st.markdown("#### Start with the samples")
            st.write(
                f"Run all {len(samples)} sample invoices in order: clean ones, typos, a fraud "
                "attempt, duplicates, a revision, a prompt injection."
            )
            if st.button("Process all samples", type="primary", key="proc_first"):
                _run_all(ctx, samples)

    left, right = st.columns([1.3, 1], gap="large")
    with left, st.container(key="card-one"):
        _one_invoice(ctx, samples, info)
    with right, st.container(key="card-all"):
        st.markdown("#### Every sample")
        st.write(
            f"Clear this database and process all {len(samples)} samples in order, as "
            "`make demo` does. In replay mode this reproduces the recorded run exactly."
        )
        sure = st.checkbox("Yes, clear the history first", key="proc_all_sure")
        if st.button("Reset and process all", disabled=not sure, key="proc_all", width="stretch"):
            _run_all(ctx, samples)
    with right, st.container(key="card-replay"):
        st.markdown("#### Why it runs offline")
        if info["mode"] == "replay":
            st.write(
                f"Every model call was recorded once ({', '.join(info['cache_models'])}"
                + (f", {info['cache_recorded']}" if info["cache_recorded"] else "")
                + ") and is replayed by a hash of the exact request. The demo needs no API "
                "key, costs nothing, and gives the same result every time."
            )
        else:
            st.write(
                f"Calls go to {info['model']} live and are recorded, so the next run can "
                "replay them offline with no key."
            )
        st.caption(
            "Change a prompt and the affected calls no longer match: they fail safe (the "
            "invoice is held), never guessed."
        )


def _one_invoice(ctx: Ctx, samples: list[Path], info: dict) -> None:
    st.markdown("#### One invoice")
    source = (
        st.segmented_control("Source", ["Sample", "Upload"], default="Sample", key="proc_src")
        or "Sample"
    )
    path: Path | None = None
    data: bytes | None = None
    up = None
    if source == "Sample":
        chosen = st.selectbox("Sample invoice", [p.name for p in samples], key="proc_sample")
        if chosen:
            path = INVOICE_DIR / chosen
            data = path.read_bytes()
    else:
        up = st.file_uploader(
            "Invoice file", type=["txt", "pdf", "json", "csv", "xml"], key="proc_upload"
        )
        if up is not None:
            data = up.getvalue()
            if info["mode"] == "replay":
                st.warning(
                    "Without an API key the agents can't read a new document: model steps "
                    "fail safe and the invoice is held for a person."
                )
    before = _processed_before(ctx.db_path, data) if data else None
    if before is not None:
        st.caption(
            f"Already processed {before['created_at'][:16].replace('T', ' ')} "
            f"({status_label(before['outcome'])}). A rerun is recorded as one and never "
            "pays twice."
        )
    b1, b2 = st.columns(2)
    go = b1.button(
        "Process again" if before is not None else "Process",
        type="primary",
        disabled=data is None,
        key="proc_go",
        width="stretch",
    )
    if before is not None and b2.button("Open the result", key="proc_show", width="stretch"):
        _open(ctx, before["id"])
    if not go:
        return
    if source == "Upload" and up is not None:
        path = save_upload(up.name, data)
    placeholder = st.empty()
    done: list[str] = []
    placeholder.markdown(_live_rail(done), unsafe_allow_html=True)

    def on_step(_path, node, _state):
        done.append(node)
        placeholder.markdown(_live_rail(done), unsafe_allow_html=True)

    report = run_files(ctx.db_path, [path], on_step=on_step)
    if report.cache_misses:
        st.session_state["flash"] = (
            "warn",
            f"{report.cache_misses} model call(s) weren't in the recording, so those steps "
            "failed safe. Reset the demo data to replay the recorded run, or set an API key.",
        )
    _open(ctx, report.results[0].submission_id)


def _run_all(ctx: Ctx, samples: list[Path]) -> None:
    bar = st.progress(0.0, text="Starting…")
    line = st.empty()

    def on_step(path, node, _state):
        line.caption(f"{path.name}: {dict(LIVE_STAGES).get(node, node)}")

    def on_done(path, result):
        n = samples.index(path) + 1
        bar.progress(
            n / len(samples),
            text=f"{n} of {len(samples)}: {path.name} → {status_label(result.outcome.value)}",
        )

    report = run_files(ctx.db_path, samples, reset=True, on_step=on_step, on_done=on_done)
    counts: dict[str, int] = {}
    for r in report.results:
        counts[r.outcome.value] = counts.get(r.outcome.value, 0) + 1
    summary = ", ".join(f"{n} {OUTCOME_STYLE[o][0].lower()}" for o, n in counts.items())
    missed = report.cache_misses
    st.session_state["flash"] = (
        "warn" if missed else "ok",
        f"Processed {len(report.results)} invoices: {summary}."
        + (f" {missed} model calls missed the recording." if missed else ""),
    )
    st.switch_page(ctx.pages["inbox"])
