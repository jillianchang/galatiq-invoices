"""Queries behind the Streamlit dashboard (app.py), kept apart from the UI so they
can be tested without Streamlit. Everything here only reads; a person's review
decisions are written by src/review.py.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from src.agents.approval import Decision, allowed_decisions
from src.checks import BLOCKING, NOTABLE, CheckResult, check_results, title
from src.config import ROOT, Policy
from src.schemas import Action, Finding, FindingSource, Gate

INVOICE_DIR = ROOT / "data" / "invoices"

# Outcome -> (label, color) for status chips.
OUTCOME_STYLE = {
    "PAID": ("Paid", "green"),
    "ON_HOLD": ("On hold", "orange"),
    "RETURNED_TO_VENDOR": ("Returned to vendor", "blue"),
    "REJECTED": ("Rejected", "red"),
    "DUPLICATE_BLOCKED": ("Duplicate blocked", "violet"),
    "SUPERSEDED": ("Superseded", "gray"),
}
ACTION_ORDER = ["DUPLICATE", "REJECT", "RETURN", "HOLD", "SCRUTINY", "WARN", "INFO"]
DECISION_WORDS = {
    "APPROVE": "approve",
    "HOLD": "hold",
    "REJECT": "reject",
    "RETURN_TO_VENDOR": "return to the vendor",
}


def connect_readonly(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def has_history(conn: sqlite3.Connection) -> bool:
    try:
        return conn.execute("SELECT COUNT(*) FROM submissions").fetchone()[0] > 0
    except sqlite3.OperationalError:  # tables not created yet
        return False


def _loads(text: str | None, default: Any) -> Any:
    if not text:
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def _dec(value: Any) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _invoice(row: sqlite3.Row) -> dict[str, Any]:
    """This submission's extracted invoice, falling back to the linked invoice record."""
    return _loads(row["invoice_json"], None) or _loads(row["data_json"], {}) or {}


def _severity(f: dict) -> int:
    return ACTION_ORDER.index(f["action"]) if f["action"] in ACTION_ORDER else 99


def _finding_rows(conn: sqlite3.Connection, submission_id: int) -> list[dict]:
    rows = [
        {
            "code": f["code"],
            "title": title(f["code"]),
            "action": f["action"],
            "message": f["message"],
            "evidence": _loads(f["evidence_json"], {}),
            "source": f["source"],
        }
        for f in conn.execute(
            "SELECT * FROM findings WHERE submission_id = ? ORDER BY id", (submission_id,)
        )
    ]
    return sorted(rows, key=_severity)


def _decisions(conn: sqlite3.Connection, submission_id: int) -> tuple[dict | None, list[dict]]:
    """(the pipeline's decision, people's review decisions oldest first)."""
    agent, people = None, []
    for d in conn.execute(
        "SELECT * FROM decisions WHERE submission_id = ? ORDER BY id", (submission_id,)
    ):
        row = {
            "decision": d["decision"],
            "gate": d["gate"],
            "approver": d["approver"],
            "reasoning": d["reasoning"],
            "recommended_action": d["recommended_action"],
            "vendor_message": d["vendor_message"],
            "notes": _loads(d["notes_json"], []),
            "critic": _loads(d["critic_json"], []),
            "decided_at": d["created_at"],
        }
        if d["approver"].startswith("human:"):
            row["reviewer"] = d["approver"].removeprefix("human:")
            people.append(row)
        else:
            agent = row
    return agent, people


def allowed_for(gate: str | None, findings: list[dict]) -> tuple[Decision, ...]:
    """What the rules let the VP agent decide for this invoice."""
    if not gate or gate == Gate.DUPLICATE:
        return ()
    objs = [
        Finding(
            code=f["code"],
            action=Action(f["action"]),
            message=f["message"],
            source=FindingSource(f["source"]),
        )
        for f in findings
    ]
    return allowed_decisions(Gate(gate), objs)


def summarize(
    outcome: str,
    gate: str | None,
    findings: list[dict],
    decision: dict | None,
    reviews: list[dict],
) -> tuple[str, str]:
    """(who decided, the main reason), e.g. ("the rules", "Total doesn't add up")."""
    blocking = [f for f in findings if Action(f["action"]) in BLOCKING]
    notable = [f for f in findings if Action(f["action"]) in NOTABLE]
    final = next((r for r in reversed(reviews) if r["decision"] != "NOTE"), None)

    if outcome == "DUPLICATE_BLOCKED":
        dup = next((f for f in findings if f["code"] == "duplicate"), None)
        of = dup["evidence"].get("of_file") if dup else None
        return "the rules", f"same invoice as {of}" if of else "duplicate of an invoice on file"
    if final is not None:
        who = final["reviewer"]
        reason = final["reasoning"] or "reviewed by a person"
        return who, reason
    if decision is None:
        who = "the rules"
    elif decision["approver"] == "policy":
        who = "the rules (agent unavailable)"
    elif len(allowed_for(gate, findings)) == 1:
        who = "the rules"
    else:
        who = "the VP agent and critic" if decision["critic"] else "the VP agent"

    if blocking:
        reason = blocking[0]["title"]
        if len(blocking) > 1:
            reason += f" (+{len(blocking) - 1} more)"
    elif outcome == "PAID":
        reason = (
            "every check passed"
            if not notable
            else f"{notable[0]['title'].lower()}, reviewed and accepted"
        )
    elif notable:
        reason = notable[0]["title"]
    else:
        reason = "held for a person's review"
    return who, reason


def short_who(who: str) -> str:
    """'the VP agent and critic' -> 'VP agent and critic', for table cells."""
    who = who.removeprefix("the ")
    return who[0].upper() + who[1:] if who else who


def headline(outcome: str, who: str, reason: str) -> str:
    label = OUTCOME_STYLE.get(outcome, (outcome, ""))[0]
    return f"{label} by {who}: {reason}"


def inbox(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """One row per processed submission, newest first."""
    rows = conn.execute(
        """
        SELECT s.id, s.source_path, s.gate, s.outcome, s.extraction_method, s.invoice_json,
               s.created_at, s.run_id, i.data_json, i.status AS invoice_status
        FROM submissions s LEFT JOIN invoices i ON i.id = s.invoice_id
        WHERE s.outcome IS NOT NULL
        ORDER BY s.id DESC
        """
    ).fetchall()
    out = []
    for r in rows:
        inv = _invoice(r)
        total = inv.get("total")
        findings = _finding_rows(conn, r["id"])
        decision, reviews = _decisions(conn, r["id"])
        who, reason = summarize(r["outcome"], r["gate"], findings, decision, reviews)
        out.append(
            {
                "id": r["id"],
                "file": r["source_path"],
                "invoice_number": inv.get("invoice_number"),
                "vendor": inv.get("vendor_name"),
                "total": float(total) if total is not None else None,
                "currency": inv.get("currency") or "USD",
                "outcome": r["outcome"],
                "gate": r["gate"],
                "findings": ", ".join(f["code"] for f in findings if f["action"] != "INFO"),
                "who": who,
                "why": f"{short_who(who)}: {reason}",
                "reviewed": bool(reviews),
                "paid": r["outcome"] == "PAID",
                "processed_at": r["created_at"],
                "run_id": r["run_id"],
            }
        )
    return out


def kpis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Headline numbers over the inbox rows, in USD as stated (non-USD is held anyway)."""

    def amount(outcomes: set[str]) -> Decimal:
        return sum(
            (Decimal(str(r["total"])) for r in rows if r["outcome"] in outcomes and r["total"]),
            Decimal("0"),
        )

    decided = [r for r in rows if r["outcome"] != "ON_HOLD" and not r.get("reviewed")]
    return {
        "processed": len(rows),
        "paid": sum(r["outcome"] == "PAID" for r in rows),
        "paid_amount": amount({"PAID"}),
        "held": sum(r["outcome"] == "ON_HOLD" for r in rows),
        "held_amount": amount({"ON_HOLD"}),
        "stopped": sum(r["outcome"] in ("REJECTED", "RETURNED_TO_VENDOR") for r in rows),
        "stopped_amount": amount({"REJECTED", "RETURNED_TO_VENDOR"}),
        "duplicates": sum(r["outcome"] == "DUPLICATE_BLOCKED" for r in rows),
        "automated": len(decided),
        "automated_pct": len(decided) / len(rows) if rows else 0.0,
    }


def inventory(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    try:
        return [
            dict(r)
            for r in conn.execute("SELECT item, stock, unit_price FROM inventory ORDER BY item")
        ]
    except sqlite3.OperationalError:
        return []


# ---------- one submission ----------


@dataclass
class Detail:
    submission: dict[str, Any]
    invoice: dict[str, Any]
    findings: list[dict[str, Any]]
    decision: dict[str, Any] | None  # the pipeline's (agent or policy)
    reviews: list[dict[str, Any]]  # people's, oldest first
    payment: dict[str, Any] | None
    timeline: list[dict[str, Any]]
    related: list[dict[str, Any]]  # other submissions of the same invoice record
    source_text: str | None
    source_kind: str | None  # "text" | "pdf" | None
    source_path: Path | None
    who: str
    reason: str
    allowed: tuple[Decision, ...]
    investigator_ran: bool

    @property
    def headline(self) -> str:
        return headline(self.submission["outcome"], self.who, self.reason)

    def checks(self, policy: Policy) -> list[CheckResult]:
        return check_results(
            self.findings,
            policy,
            extraction_failed=self.submission["extraction_method"] == "failed",
            investigator_ran=self.investigator_ran,
        )


def _source(location: str | None, name: str) -> tuple[str | None, str | None, Path | None]:
    candidates = [Path(location)] if location else []
    candidates.append(INVOICE_DIR / name)
    for path in candidates:
        if path.is_file():
            if path.suffix.lower() == ".pdf":
                from src.parsers.documents import load_document

                try:
                    return load_document(path)[0], "pdf", path
                except Exception:
                    return None, "pdf", path
            return path.read_text(errors="replace"), "text", path
    return None, None, None


def detail(conn: sqlite3.Connection, submission_id: int) -> Detail | None:
    s = conn.execute(
        """
        SELECT s.*, i.data_json, i.status AS invoice_status, i.revision, i.superseded_by
        FROM submissions s LEFT JOIN invoices i ON i.id = s.invoice_id WHERE s.id = ?
        """,
        (submission_id,),
    ).fetchone()
    if s is None:
        return None
    findings = _finding_rows(conn, submission_id)
    decision, reviews = _decisions(conn, submission_id)
    p = conn.execute(
        "SELECT * FROM payments WHERE invoice_id = ? ORDER BY id DESC LIMIT 1",
        (s["invoice_id"],),
    ).fetchone()
    timeline = [
        {"ts": e["ts"], "node": e["node"], "event": e["event"], **_loads(e["payload_json"], {})}
        for e in conn.execute(
            "SELECT * FROM audit_events WHERE submission_id = ? ORDER BY id", (submission_id,)
        )
    ]
    investigator_ran = any(e["node"] == "validation" and e.get("investigator") for e in timeline)
    related = [
        dict(r)
        for r in conn.execute(
            "SELECT id, source_path, outcome, created_at FROM submissions "
            "WHERE invoice_id = ? AND id <> ? AND outcome IS NOT NULL ORDER BY id",
            (s["invoice_id"], submission_id),
        )
    ]
    text, kind, path = _source(s["source_location"], s["source_path"])
    submission = {
        "id": s["id"],
        "file": s["source_path"],
        "run_id": s["run_id"],
        "gate": s["gate"],
        "outcome": s["outcome"],
        "extraction_method": s["extraction_method"],
        "invoice_status": s["invoice_status"],
        "revision": s["revision"],
        "processed_at": s["created_at"],
    }
    who, reason = summarize(s["outcome"], s["gate"], findings, decision, reviews)
    return Detail(
        submission=submission,
        invoice=_invoice(s),
        findings=findings,
        decision=decision,
        reviews=reviews,
        payment=dict(p) if p is not None else None,
        timeline=timeline,
        related=related,
        source_text=text,
        source_kind=kind,
        source_path=path,
        who=who,
        reason=reason,
        allowed=allowed_for(s["gate"], findings),
        investigator_ran=investigator_ran,
    )


# ---------- the pipeline at a glance ----------


def steps(d: Detail) -> list[tuple[str, str]]:
    """The stages as (label, state): done, flagged, failed, skipped, waiting, or the
    outcome itself (paid, held, rejected, returned, duplicate) for the last one."""
    out = [("Read", "failed" if d.submission["extraction_method"] == "failed" else "done")]
    blocking = any(Action(f["action"]) in BLOCKING for f in d.findings)
    out.append(("Checks", "flagged" if blocking else "done"))
    if d.decision is None or not d.allowed:
        out.append(("VP agent", "skipped"))
    elif d.decision["approver"] == "policy":
        out.append(("VP agent unavailable", "failed"))
    else:
        out.append(("VP agent + critic" if d.decision["critic"] else "VP agent", "done"))
    outcome = d.submission["outcome"]
    if d.reviews or outcome == "ON_HOLD":
        decided = any(r["decision"] != "NOTE" for r in d.reviews)
        out.append(("Person", "done" if decided else "waiting"))
    final = {
        "PAID": "paid",
        "ON_HOLD": "held",
        "REJECTED": "rejected",
        "RETURNED_TO_VENDOR": "returned",
        "DUPLICATE_BLOCKED": "duplicate",
    }.get(outcome, "held")
    out.append((OUTCOME_STYLE.get(outcome, (outcome, ""))[0], final))
    return out


def totals(inv: dict[str, Any]) -> list[tuple[str, Decimal | None]]:
    """Stated vs recomputed totals, the arithmetic the math check does."""
    lines = inv.get("line_items") or []

    def amount(li: dict) -> Decimal:
        stated = _dec(li.get("amount"))
        if stated is not None:
            return stated
        return (_dec(li.get("quantity")) or Decimal(0)) * (_dec(li.get("unit_price")) or Decimal(0))

    line_sum = sum((amount(li) for li in lines), Decimal("0"))
    subtotal = _dec(inv.get("subtotal"))
    tax = _dec(inv.get("tax_amount")) or Decimal("0")
    shipping = _dec(inv.get("shipping")) or Decimal("0")
    stated = _dec(inv.get("total"))
    recomputed = (subtotal if subtotal is not None else line_sum) + tax + shipping
    rows: list[tuple[str, Decimal | None]] = [("Lines add up to", line_sum)]
    if subtotal is not None:
        rows.append(("Subtotal stated", subtotal))
    if inv.get("tax_amount") is not None:
        rows.append(("Tax", tax))
    if inv.get("shipping") is not None:
        rows.append(("Shipping", shipping))
    rows += [
        ("Total stated", stated),
        ("Total recomputed", recomputed),
        ("Difference", None if stated is None else stated - recomputed),
    ]
    return rows


def _base_name(raw: str | None) -> str:
    return (raw or "").split("(")[0].strip().lower()


# Evidence keys on a finding's "lines" entries -> the line item field they record.
LINE_EVIDENCE = {"note": "note", "quantity": "quantity", "stated": "amount"}


def _same(value: Any, other: Any) -> bool:
    """Equal as numbers when both are numeric (\"5\" == \"5.00\"), else as text."""
    a, b = _dec(value), _dec(other)
    if a is not None and b is not None:
        return a == b
    return str(value or "") == str(other or "")


def line_flags(inv: dict[str, Any], findings: list[dict]) -> dict[int, list[str]]:
    """Line item index -> titles of the findings about that line."""
    lines = inv.get("line_items") or []
    flags: dict[int, list[str]] = {}

    def mark(index: int, f: dict) -> None:
        if f["title"] not in flags.setdefault(index, []):
            flags[index].append(f["title"])

    for f in findings:
        ev = f["evidence"]
        if f["code"] == "stock_exceeded":
            skus = {o.get("item") for o in ev.get("items", [])}
            for i, li in enumerate(lines):
                if li.get("sku") in skus:
                    mark(i, f)
        elif f["code"] == "price_over_catalog":
            catalog = _dec(ev.get("catalog_price"))
            for i, li in enumerate(lines):
                if li.get("sku") == ev.get("item") and _dec(li.get("unit_price")) != catalog:
                    mark(i, f)
        elif f["code"] in ("unknown_item", "no_catalog_items", "incomplete_line_item"):
            names = set(ev.get("items", []))
            for i, li in enumerate(lines):
                if li.get("raw_name") in names:
                    mark(i, f)
        elif "lines" in ev:
            # Each entry names the line's item plus other fields (note, quantity) that
            # tell apart several lines of the same item.
            for x in ev["lines"]:
                for i, li in enumerate(lines):
                    if li.get("raw_name") == x.get("item") and all(
                        _same(li.get(field), x[key])
                        for key, field in LINE_EVIDENCE.items()
                        if key in x
                    ):
                        mark(i, f)
    return flags


_WORD_PATTERNS = {
    "total_mismatch": r"(?<!sub)total",
    "missing_total": r"(?<!sub)total",
    "subtotal_mismatch": r"subtotal",
    "tax_mismatch": r"\btax",
    "terms_due_mismatch": r"\bdue\b|terms",
    "unparseable_due_date": r"\bdue\b",
}


def source_highlights(
    text: str | None, inv: dict[str, Any], findings: list[dict]
) -> dict[int, list[str]]:
    """Source line number (1-based) -> titles of the findings that point at it."""
    if not text:
        return {}
    src = text.splitlines()
    low = [s.lower() for s in src]
    out: dict[int, list[str]] = {}

    def mark(n: int, t: str) -> None:
        if t not in out.setdefault(n, []):
            out[n].append(t)

    lines = inv.get("line_items") or []
    for index, titles in line_flags(inv, findings).items():
        li = lines[index]
        name = _base_name(li.get("raw_name"))
        if not name:
            continue
        scored = []
        for n, s in enumerate(low, 1):
            if name not in s:
                continue
            score = 0
            price = _dec(li.get("unit_price"))
            if price is not None and (f"{price:,.2f}" in s or f"{price:.2f}" in s):
                score += 2
            qty = _dec(li.get("quantity"))
            if qty is not None and re.search(rf"\b{qty.normalize():f}\b", s):
                score += 1
            scored.append((score, n))
        if scored:
            best = max(score for score, _ in scored)
            for score, n in scored:
                if score == best:
                    for t in titles:
                        mark(n, t)

    for f in findings:
        if f["action"] == "INFO":
            continue
        pattern = _WORD_PATTERNS.get(f["code"])
        if f["code"] == "non_usd_currency" and inv.get("currency"):
            pattern = re.escape(str(inv["currency"]).lower())
        phrases = f["evidence"].get("matched") or []
        for n, s in enumerate(low, 1):
            if (pattern and re.search(pattern, s)) or any(p in s for p in phrases):
                mark(n, f["title"])
    return out


# ---------- where each extracted value came from ----------

FIELD_LABELS = {
    "invoice_number": "Invoice number",
    "vendor_name": "Vendor",
    "vendor_address": "Vendor address",
    "invoice_date": "Invoice date",
    "due_date": "Due date",
    "payment_terms": "Payment terms",
    "currency": "Currency",
    "subtotal": "Subtotal",
    "tax_amount": "Tax",
    "shipping": "Shipping",
    "total": "Total",
    "revision": "Revision",
}
MONEY_WORDS = {
    "subtotal": r"sub\s*-?\s*total",
    "tax_amount": r"\btax|vat",
    "shipping": r"ship|freight|delivery",
    "total": r"(?<!sub)(?<!sub )total|amount due|balance due",
}
_DATE_FORMATS = (
    "%Y-%m-%d",
    "%B %d, %Y",
    "%b %d, %Y",
    "%m/%d/%Y",
    "%d/%m/%Y",
    "%Y/%m/%d",
    "%d %B %Y",
    "%d %b %Y",
    "%B %d %Y",
    "%m-%d-%Y",
)


def _squash_text(text: str) -> str:
    from src.grounding import _squash

    return _squash(text)


def _date_forms(value: str) -> list[str]:
    from datetime import date

    try:
        d = date.fromisoformat(str(value))
    except ValueError:
        return [_squash_text(str(value))]
    forms = {_squash_text(d.strftime(f)) for f in _DATE_FORMATS}
    forms.add(_squash_text(f"{d:%B} {d.day}, {d.year}"))  # "January 5, 2026"
    return sorted(forms)


def field_sources(text: str | None, inv: dict[str, Any]) -> list[dict[str, Any]]:
    """Each extracted value with the document lines it appears on: the grounding check,
    made visible. Values the document doesn't state (a defaulted currency) are marked."""
    if not text:
        return []
    from src.grounding import source_numbers

    lines = text.splitlines()
    squashed = [_squash_text(s) for s in lines]
    # CSV rows join fields with commas, which would read as thousands separators.
    numbers = [source_numbers(s) | source_numbers(s.replace(",", " ")) for s in lines]
    out = []

    def find_text(value: str) -> list[int]:
        target = _squash_text(value)
        return [n for n, s in enumerate(squashed, 1) if target and target in s]

    def find_number(value: Decimal) -> list[int]:
        return [n for n, nums in enumerate(numbers, 1) if value in nums]

    for field, label in FIELD_LABELS.items():
        value = inv.get(field)
        if value in (None, ""):
            continue
        if field in ("subtotal", "tax_amount", "shipping", "total"):
            found = find_number(Decimal(str(value)))
            # The same number can appear twice (subtotal = total): prefer the labelled line.
            word = MONEY_WORDS[field]
            labelled = [n for n in found if re.search(word, lines[n - 1].lower())]
            found = labelled or found
        elif field in ("invoice_date", "due_date"):
            forms = _date_forms(value)
            found = [n for n, s in enumerate(squashed, 1) if any(f in s for f in forms)]
        else:
            found = find_text(str(value))
            if not found and field == "vendor_name":  # "Acme Corp." vs "Acme Corp"
                found = find_text(str(value).rstrip("."))
        assumed = field == "currency" and not found and str(value).upper() == "USD"
        out.append({"field": label, "value": str(value), "lines": found, "assumed": assumed})

    for i, li in enumerate(inv.get("line_items") or [], 1):
        name = _base_name(li.get("raw_name"))
        hits = [n for n, s in enumerate(squashed, 1) if name and _squash_text(name) in s]
        price = _dec(li.get("unit_price"))
        qty = _dec(li.get("quantity"))
        for label, value in (("quantity", qty), ("unit price", price)):
            if value is None:
                continue
            found = [n for n in hits if value in numbers[n - 1]]
            if not found:  # XML and key-value CSV put each value on the lines after the name
                found = [
                    n + k
                    for n in hits
                    for k in range(1, 4)
                    if n + k <= len(lines) and value in numbers[n + k - 1]
                ][:1]
            out.append(
                {
                    "field": f"Line {i} {label}",
                    "value": f"{li.get('raw_name')}: {value}",
                    "lines": found,
                    "assumed": False,
                }
            )
    return out


# ---------- eval reports ----------

EVAL_RESULTS = ROOT / "evals" / "results"


def eval_reports(root: Path | None = None) -> list[Path]:
    """report.json files from eval runs, newest first."""
    root = root or EVAL_RESULTS
    if not root.is_dir():
        return []
    return sorted(root.glob("*/report.json"), key=lambda p: p.parent.name, reverse=True)


def load_report(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return None
