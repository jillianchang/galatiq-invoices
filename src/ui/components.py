"""Pieces of the case view: the progress rail, the case-file timeline, the essentials
card, the findings list, and the document view."""

from __future__ import annotations

import html
import json
from decimal import Decimal
from pathlib import Path

import pandas as pd
import streamlit as st

from src.checks import CheckResult
from src.dashboard_data import (
    DECISION_WORDS,
    OUTCOME_STYLE,
    Detail,
    field_sources,
    line_flags,
    source_highlights,
    totals,
)
from src.ui.theme import COLORS, esc, tag

OUTCOME_COLOR = {
    "PAID": "green",
    "ON_HOLD": "amber",
    "RETURNED_TO_VENDOR": "blue",
    "REJECTED": "red",
    "DUPLICATE_BLOCKED": "plum",
    "SUPERSEDED": "plain",
}
STATUS_ICON = {
    "PAID": "🟢",
    "ON_HOLD": "🟠",
    "RETURNED_TO_VENDOR": "🔵",
    "REJECTED": "🔴",
    "DUPLICATE_BLOCKED": "🟣",
    "SUPERSEDED": "⚪",
}
# Finding action -> (icon, color, what it does to payment)
ACTION_LOOK = {
    "DUPLICATE": ("⧉", "plum", "blocks payment: duplicate"),
    "REJECT": ("✕", "red", "blocks payment: reject"),
    "RETURN": ("↩", "blue", "blocks payment: back to the vendor"),
    "HOLD": ("‖", "amber", "blocks payment: needs a person"),
    "SCRUTINY": ("!", "plain", "extra scrutiny, doesn't block"),
    "WARN": ("!", "plain", "worth noting, doesn't block"),
    "INFO": ("i", "plain", "for the record"),
}
CHECK_LOOK = {
    "blocked": ("✕", "red"),
    "flagged": ("!", "amber"),
    "passed": ("✓", "green"),
    "skipped": ("–", "plain"),
}
BLOCKING = ("DUPLICATE", "REJECT", "RETURN", "HOLD")


def money(value, currency: str | None = "USD") -> str:
    if value is None:
        return "—"
    amount = Decimal(str(value))
    sign = "-" if amount < 0 else ""
    if (currency or "USD") == "USD":
        return f"{sign}${abs(amount):,.2f}"
    symbol = {"EUR": "€", "GBP": "£"}.get(currency or "")
    return f"{sign}{symbol}{abs(amount):,.2f}" if symbol else f"{amount:,.2f} {currency}"


def status_label(outcome: str) -> str:
    return f"{STATUS_ICON.get(outcome, '⚪')} {OUTCOME_STYLE.get(outcome, (outcome, ''))[0]}"


def outcome_tag(outcome: str | None) -> str:
    label = OUTCOME_STYLE.get(outcome or "", (outcome or "unknown", ""))[0]
    return tag(label, OUTCOME_COLOR.get(outcome or "", "plain"))


def allowed_text(d: Detail) -> str:
    if not d.allowed:
        return "Blocked before the VP agent: the original is already on file."
    words = [DECISION_WORDS[a.value] for a in d.allowed]
    if len(words) == 1:
        return f"Policy left one option: {words[0]}."
    return "Policy let the VP agent " + " or ".join(words) + "."


# ---------- progress rail ----------


def rail(stages: list[tuple[str, str]]) -> str:
    """Numbered stages; a last stage in an outcome state (paid, held, ...) is a pill."""
    ends = {"paid", "held", "rejected", "returned", "duplicate"}
    marks = {"done": "✓", "failed": "✕", "flagged": "!", "waiting": "…"}
    parts = []
    for n, (label, state) in enumerate(stages, 1):
        if state in ends:
            parts.append(f'<div class="s end {state}"><div class="d">{esc(label)}</div></div>')
        else:
            mark = marks.get(state, str(n))
            parts.append(f'<div class="s {state}"><div class="d">{mark}</div>{esc(label)}</div>')
    return '<div class="rail">' + "".join(parts) + "</div>"


def share_bar(rows: list[dict]) -> str:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    total = sum(counts.values()) or 1
    order = [o for o in OUTCOME_COLOR if counts.get(o)]
    bar = "".join(
        f'<div style="width:{counts[o] / total:.2%};background:{COLORS[OUTCOME_COLOR[o]][0]}">'
        "</div>"
        for o in order
    )
    legend = "".join(
        f'<span><i style="background:{COLORS[OUTCOME_COLOR[o]][0]}"></i>'
        f"{OUTCOME_STYLE[o][0]} {counts[o]}</span>"
        for o in order
    )
    return f'<div class="share">{bar}</div><div class="legend">{legend}</div>'


# ---------- findings and checks ----------


def findings_html(findings: list[dict]) -> str:
    items = []
    for f in findings:
        if f["action"] == "INFO":
            continue
        icon, color, effect = ACTION_LOOK.get(f["action"], ("?", "plain", ""))
        fg, bg = COLORS[color]
        source = "raised by the investigator agent" if f["source"] == "llm" else "found by a rule"
        items.append(
            f'<div class="find"><div class="ic" style="color:{fg};background:{bg}">{icon}</div>'
            f'<div><div class="t">{esc(f["title"])}</div><div class="m">{esc(f["message"])}</div>'
            f'<div class="p">{source} · {effect}</div></div></div>'
        )
    return "".join(items)


def checklist_html(checks: list[CheckResult]) -> str:
    items = []
    for c in checks:
        icon, color = CHECK_LOOK[c.status]
        fg, bg = COLORS[color]
        found = "; ".join(dict.fromkeys(f["title"] for f in c.findings if f["action"] != "INFO"))
        status = c.status + (f": {found}" if found else "")
        items.append(
            f'<div class="find"><div class="ic" style="color:{fg};background:{bg}">{icon}</div>'
            f'<div><div class="t">{esc(c.check.name)} <span class="muted">· {esc(status)}</span>'
            f'</div><div class="m">{esc(c.description)}</div></div></div>'
        )
    return "".join(items)


# ---------- case file timeline ----------


def _entry(who: str, cls: str, actor: str, title: str, body: str = "", extra: str = "") -> str:
    body_html = f'<div class="b">{body}</div>' if body else ""
    return (
        f'<div class="e"><div class="who {cls}">{who}</div><div class="actor">{esc(actor)}</div>'
        f'<div class="t">{esc(title)}</div>{body_html}{extra}</div>'
    )


def _initials(name: str) -> str:
    parts = [p for p in name.split() if p[:1].isalpha()]
    return "".join(p[0] for p in parts[:2]).upper() or "ME"


def _read_entry(d: Detail) -> str:
    file = d.submission["file"]
    method = d.submission["extraction_method"]
    if method == "parser":
        return _entry("P", "", "Parser", f"Read {file}", "A structured file: no model needed.")
    if method == "llm":
        return _entry(
            "EX",
            "agent",
            "Extraction agent",
            f"Read {file}",
            "Every value it extracted was checked against the document text.",
        )
    return _entry("✕", "stop", "Extraction", "Couldn't read the invoice", "Held, not guessed.")


def _rules_entry(checks: list[CheckResult]) -> str:
    rule_checks = [c for c in checks if c.check.kind != "agent"]
    passed = sum(c.status == "passed" for c in rule_checks)
    found = [f for c in rule_checks for f in c.findings]
    stopped = [f["title"] for f in found if f["action"] in BLOCKING]
    noted = [f["title"] for f in found if f["action"] in ("SCRUTINY", "WARN")]
    body = []
    if stopped:
        body.append("Stopped payment: " + esc("; ".join(dict.fromkeys(stopped))) + ".")
    if noted:
        body.append("Noted: " + esc("; ".join(dict.fromkeys(noted))) + ".")
    n = len(rule_checks)
    return _entry("R", "", f"Rules · {n} checks", f"{passed} of {n} passed", " ".join(body))


GATE_WORDS = {
    "ELIGIBLE": "Eligible to pay",
    "HOLD": "Needs a person",
    "RETURN_TO_VENDOR": "Back to the vendor",
    "REJECT": "Reject",
    "DUPLICATE": "Duplicate",
}


def allowed_short(d: Detail) -> str:
    if not d.allowed:
        return "Nothing: duplicate"
    words = [DECISION_WORDS[a.value] for a in d.allowed]
    return (" or ".join(words)).capitalize()


def _gate_entry(d: Detail) -> str:
    gate = d.submission["gate"] or ""
    if not d.allowed:
        return ""
    return _entry(
        "PG",
        "gate",
        "Policy gate · code, not a model",
        f"{GATE_WORDS.get(gate, gate)} · the VP agent may {allowed_short(d).lower()}",
        "The findings set what the VP agent is allowed to decide. Anything outside that is "
        "replaced by the safe default, and the critic can only push toward caution, never "
        "toward paying.",
    )


CHECK_WORDS = {
    "recompute_totals": "recomputed the totals",
    "source_lines": "read the document",
    "check_stock": "checked stock",
    "compare_price": "compared a price with the catalog",
    "lookup_item": "looked up an item",
    "invoice_history": "looked at the vendor's history",
}


def _check_label(check: dict) -> str:
    """A critic tool call in words, with its key result where it has one."""
    words = CHECK_WORDS.get(check["tool"], check["tool"])
    try:
        args = json.loads(check.get("arguments") or "{}")
        result = json.loads(check.get("result") or "{}")
    except (TypeError, ValueError):
        return words
    if check["tool"] == "recompute_totals" and result.get("difference") not in (None, "0", "0.00"):
        return f"{words} (off by {result['difference']})"
    if check["tool"] == "source_lines" and args.get("text"):
        return f"{words} for “{args['text']}”"
    return words


def _vp_entry(d: Detail) -> str:
    dec = d.decision
    if not d.allowed:
        return _entry("§", "", "Policy", "Blocked as a duplicate", esc(d.reason) + ".")
    if dec is None:
        return ""
    word = DECISION_WORDS.get(dec["decision"], dec["decision"].lower())
    if dec["approver"] == "policy":
        return _entry(
            "!", "stop", "VP agent unavailable", f"Policy decided to {word}", esc(dec["reasoning"])
        )
    replies = []
    for rnd in dec["critic"]:
        agrees = rnd["verdict"] == "agree"
        objections = "".join(f"<li>{esc(o)}</li>" for o in rnd["objections"])
        checks = "; ".join(_check_label(k) for k in rnd.get("checks", []))
        checked = f'<div class="muted" style="margin-top:4px">Checked: {esc(checks)}</div>'
        replies.append(
            f'<div class="reply"><div class="actor">Critic · round {rnd["round"]}</div>'
            f'<div class="t">{"Agrees" if agrees else "Objects"}</div>'
            f'<div class="b">{esc(rnd.get("summary") or "")}'
            f"{f'<ul>{objections}</ul>' if objections else ''}</div>"
            f"{checked if checks else ''}</div>"
        )
    if not dec["critic"]:
        replies.append(
            '<div class="muted" style="margin-top:6px">No critic review: a clean invoice '
            "under the approval threshold.</div>"
        )
    return _entry(
        "VP",
        "agent",
        "VP agent",
        f"Decided to {word}",
        esc(dec["reasoning"]),
        "".join(replies),
    )


def _outcome_entry(d: Detail) -> str:
    outcome, dec, p = d.submission["outcome"], d.decision, d.payment
    if outcome == "PAID" and p:
        when = (p["completed_at"] or p["created_at"])[:16].replace("T", " ")
        return _entry(
            "$",
            "money",
            "Payment",
            f"Paid {money(p['amount'])} to {p['vendor']}",
            f"{when}. Recorded under an idempotency key, so a rerun can't pay it twice.",
        )
    if outcome == "RETURNED_TO_VENDOR":
        msg = dec["vendor_message"] if dec else None
        return _entry("↩", "", "Back to the vendor", "Returned for correction", esc(msg or ""))
    if outcome == "REJECTED":
        return _entry("✕", "stop", "Outcome", "Rejected: not paid")
    if outcome == "DUPLICATE_BLOCKED":
        return _entry("⧉", "", "Outcome", "Not paid: the original is already on file")
    nxt = dec["recommended_action"] if dec else ""
    return _entry("…", "", "Waiting", "On hold for a person", esc(nxt or ""))


def timeline_html(d: Detail, checks: list[CheckResult]) -> str:
    out = [_read_entry(d), _rules_entry(checks)]
    if d.investigator_ran:
        raised = [f["title"] for f in d.findings if f["source"] == "llm"]
        out.append(
            _entry(
                "IN",
                "agent",
                "Investigator agent",
                "Raised: " + "; ".join(raised) if raised else "Found nothing the rules missed",
                "Looked up the vendor's history and the items for fraud signals.",
            )
        )
    out.append(_gate_entry(d))
    out.append(_vp_entry(d))
    word = {"APPROVE": "Approved", "REJECT": "Rejected", "NOTE": "Added a note"}
    for r in d.reviews:
        notes = "".join(f"<li>{esc(n)}</li>" for n in r["notes"])
        out.append(
            _entry(
                _initials(r["reviewer"]),
                "person",
                f"{r['reviewer']} · {r['decided_at'][:16].replace('T', ' ')}",
                word.get(r["decision"], r["decision"]),
                esc(r["reasoning"]) + (f"<ul>{notes}</ul>" if notes else ""),
            )
        )
    out.append(_outcome_entry(d))
    return '<div class="tl">' + "".join(out) + "</div>"


# ---------- essentials ----------


def _kv(k: str, v: str, cls: str = "") -> str:
    return f'<div class="kv {cls}"><span class="k">{k}</span><span class="v">{v}</span></div>'


def essentials_html(d: Detail) -> str:
    inv = d.invoice
    cur = inv.get("currency") or "USD"
    rows = [
        _kv("Invoice date", esc(inv.get("invoice_date") or inv.get("invoice_date_raw") or "—")),
        _kv("Due", esc(inv.get("due_date") or inv.get("due_date_raw") or "—")),
        _kv("Terms", esc(inv.get("payment_terms") or "—")),
        _kv("Currency", esc(cur)),
    ]
    if inv.get("revision"):
        rows.append(_kv("Revision", esc(inv["revision"])))
    lines = inv.get("line_items") or []
    flags = line_flags(inv, d.findings)
    # A finding on every line (e.g. stock, summed per item) is said once above, not per line.
    per_line = [set(flags.get(i, [])) for i in range(len(lines))]
    everywhere = set.intersection(*per_line) if per_line else set()
    items = []
    for i, li in enumerate(lines):
        qty = li.get("quantity")
        amount = li.get("amount")
        if amount is None and qty is not None and li.get("unit_price") is not None:
            amount = Decimal(str(qty)) * Decimal(str(li["unit_price"]))
        name = esc(li.get("raw_name") or "—") + (f" × {esc(qty)}" if qty is not None else "")
        marks = "".join(tag(t, "amber") for t in flags.get(i, []) if t not in everywhere)
        items.append(_kv(name + (f"<br>{marks}" if marks else ""), money(amount, cur)))
    sums = []
    for label, value in totals(inv):
        if label == "Lines add up to":
            continue
        if label == "Difference":
            if value not in (None, 0):
                sums.append(_kv("Off by", money(value, cur), "warn"))
            continue
        sums.append(_kv(label, money(value, cur)))
    return (
        '<div class="label">Invoice details</div>'
        + "".join(rows)
        + (f'<div class="label" style="margin-top:16px">{len(lines)} lines</div>' if lines else "")
        + "".join(items)
        + '<div class="label" style="margin-top:16px">Totals</div>'
        + "".join(sums)
    )


def summary_strip(d: Detail) -> str:
    """Four facts across the top of a case: amount, due, what policy allowed, and how
    the invoice was read and verified."""
    inv, sub = d.invoice, d.submission
    cur = inv.get("currency") or "USD"
    sources = field_sources(d.source_text, inv)
    located = sum(bool(f["lines"]) for f in sources)
    stated = sum(not f["assumed"] for f in sources)
    method = sub["extraction_method"]
    if method == "llm":
        read = (f"{located} of {stated}", "values found in the document by the grounding check")
    elif method == "parser":
        fmt = Path(sub["file"]).suffix.lstrip(".").upper() or "file"
        read = (f"Parsed {fmt}", f"{located} of {stated} values located in the file")
    else:
        read = ("Unreadable", "held rather than guessed")
    cells = [
        ("Amount", money(inv.get("total"), cur), cur),
        (
            "Due",
            esc(inv.get("due_date") or inv.get("due_date_raw") or "—"),
            esc(inv.get("payment_terms") or "no terms stated"),
        ),
        (
            "Policy allowed",
            esc(allowed_short(d)),
            f"gate: {esc(GATE_WORDS.get(sub['gate'] or '', sub['gate'] or '—').lower())}",
        ),
        ("Read and verified", esc(read[0]), esc(read[1])),
    ]
    return (
        '<div class="strip4">'
        + "".join(
            f'<div class="c"><div class="label">{k}</div><div class="v">{v}</div>'
            f'<div class="n">{n}</div></div>'
            for k, v, n in cells
        )
        + "</div>"
    )


# ---------- document and audit ----------


def source_html(
    text: str, highlights: dict[int, list[str]], provenance: set[int] | None = None
) -> str:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        tags = highlights.get(n)
        cls = "ln hl" if tags else ("ln pv" if provenance and n in provenance else "ln")
        note = f'<span class="tag2">{esc(", ".join(tags))}</span>' if tags else ""
        out.append(
            f'<div class="{cls}"><span class="no">{n}</span>'
            f'<span class="txt">{html.escape(line) or "&nbsp;"}</span>{note}</div>'
        )
    return '<div class="src">' + "".join(out) + "</div>"


def render_document(d: Detail, *, key: str) -> None:
    inv = d.invoice
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        sources = field_sources(d.source_text, inv)
        st.markdown(
            '<div class="label">What was extracted, and where it came from</div>',
            unsafe_allow_html=True,
        )
        if sources:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Field": f["field"],
                            "Value": f["value"],
                            "Found on": "assumed"
                            if f["assumed"]
                            else ", ".join(f"line {n}" for n in f["lines"][:3]) or "not found",
                        }
                        for f in sources
                    ]
                ),
                hide_index=True,
                width="stretch",
                height=min(38 + 35 * len(sources), 560),
            )
            if d.submission["extraction_method"] == "llm":
                st.caption(
                    "The extraction agent's output is accepted only if every value appears in "
                    "the document; otherwise it's sent back with the specific mismatch."
                )
        else:
            st.caption("Nothing was extracted.")
    with right:
        if d.source_text is None:
            st.caption("The source file isn't available on this machine.")
            return
        hl = source_highlights(d.source_text, inv, d.findings)
        label = "The document" + (" (PDF, as extracted text)" if d.source_kind == "pdf" else "")
        st.markdown(f'<div class="label">{label}</div>', unsafe_allow_html=True)
        used = {n for f in field_sources(d.source_text, inv) for n in f["lines"]}
        st.markdown(source_html(d.source_text, hl, used), unsafe_allow_html=True)
        st.caption(
            "Green edge: a line an extracted value came from."
            + (" Amber: a line a check points at." if hl else "")
        )
        if d.source_path is not None and Path(d.source_path).is_file():
            st.download_button(
                "Download original",
                Path(d.source_path).read_bytes(),
                file_name=Path(d.source_path).name,
                key=f"dl-{key}-{d.submission['id']}",
            )


def render_audit(d: Detail) -> None:
    if d.timeline:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": e["ts"][11:23],
                        "Step": e["node"],
                        "Result": e["event"],
                        "Details": json.dumps(
                            {k: v for k, v in e.items() if k not in ("ts", "node", "event")},
                            default=str,
                        ),
                    }
                    for e in d.timeline
                ]
            ),
            hide_index=True,
            width="stretch",
            column_config={"Details": st.column_config.TextColumn(width="large")},
        )
        st.caption(
            f"Full model detail (prompts, tokens, retries): traces/{d.submission['run_id']}.jsonl"
        )
    for f in d.findings:
        if f["evidence"]:
            with st.expander(f"Evidence: {f['title']}"):
                st.json(f["evidence"])
    if d.related:
        st.markdown(
            '<div class="label">Other submissions of this invoice</div>', unsafe_allow_html=True
        )
        for r in d.related:
            st.markdown(
                f"- `{r['source_path']}` · {status_label(r['outcome'])} · "
                f"{r['created_at'][:16].replace('T', ' ')}"
            )
