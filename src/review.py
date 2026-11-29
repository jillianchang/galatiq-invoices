"""Human review of held invoices: the person the pipeline hands off to.

The pipeline holds an invoice when a check needs a person (stock, an unknown
item, a vendor name change, a currency without a confirmed rate, ...). Here a
reviewer approves, rejects, or adds a note, and the decision is recorded next
to the agents' in the audit trail.

What a person may do is decided here, not in the UI, so the dashboard can
only offer actions this module would accept:
- Only invoices on hold, and only the latest submission of each, are reviewable.
- Approving pays through the same idempotent `pay_invoice` as the pipeline.
  A revision of a paid invoice pays only the difference; a non-USD invoice
  needs the reviewer's exchange rate.
- Each risky finding needs an explicit confirmation, and every decision a note.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal

from src.checks import BLOCKING, title
from src.config import Policy
from src.payment import mock_payment, pay_invoice
from src.schemas import Action, Invoice, Status

ReviewAction = Literal["approve", "reject", "note"]
CENTS = Decimal("0.01")

# What a reviewer must confirm before overriding each finding.
CONFIRMATIONS: dict[str, str] = {
    "vendor_identity_change": "I confirmed the vendor's new name and bank details with a contact "
    "we already had on file, not one from this invoice.",
    "bank_detail_change": "I confirmed the new bank details with a contact we already had on file.",
    "suspicious_vendor_address": "I verified the vendor's address independently.",
    "suspected_fraud": "I investigated the fraud concern and I'm satisfied the invoice is genuine.",
    "prompt_injection": "I read the text that tries to steer the approval, and I'm approving on "
    "the invoice's merits.",
    "payment_pressure": "I'm not approving because of the pressure to pay quickly.",
    "stock_exceeded": "I confirmed we received these quantities.",
    "unknown_item": "I confirmed we ordered the items that aren't in our catalog.",
    "price_over_catalog": "I accept the price above catalog.",
    "vendor_lookalike": "I confirmed this is a real, separate vendor, using a contact we already "
    "had on file, and not the vendor whose name it resembles.",
    "split_invoice": "I confirmed these are separate purchases, not one purchase split to stay "
    "under the approval threshold.",
    "self_verification": "I checked the PO and goods receipt in our own records, not from the "
    "invoice's claims.",
    "hidden_text": "I read the hidden text and I'm approving on the invoice's visible merits.",
}
# Findings that suggest fraud: approving over them is an override, worded as one.
HIGH_RISK = {
    "vendor_identity_change",
    "bank_detail_change",
    "suspicious_vendor_address",
    "suspected_fraud",
    "prompt_injection",
    "payment_pressure",
    "vendor_lookalike",
    "self_verification",
    "hidden_text",
}


class ReviewError(Exception):
    """The requested review action isn't allowed or is incomplete."""


@dataclass
class ReviewCase:
    submission_id: int
    invoice_id: int
    file: str
    invoice: Invoice
    gate: str
    findings: list[dict]
    reasons: list[dict]  # the blocking findings: why a person is needed
    currency: str
    can_approve: bool = True
    approve_blocked: str | None = None  # why approving isn't possible
    pay_amount: Decimal | None = None  # in the invoice's currency, before any FX
    pay_difference: bool = False
    pay_explainer: str | None = None
    fx_rate: Decimal | None = None  # policy reference rate, for non-USD invoices
    confirmations: list[str] = field(default_factory=list)
    high_risk: bool = False

    def usd_amount(self, fx_rate: Decimal | None = None) -> Decimal | None:
        if self.pay_amount is None:
            return None
        if self.currency == "USD":
            return self.pay_amount
        rate = fx_rate or self.fx_rate
        return (self.pay_amount * rate).quantize(CENTS) if rate else None


@dataclass
class ReviewResult:
    outcome: Status
    message: str
    paid: Decimal | None = None


def queue(conn: sqlite3.Connection) -> list[int]:
    """Submission ids waiting for a person, oldest first: on hold, and the latest
    (non-duplicate) submission of an invoice that is itself still on hold."""
    rows = conn.execute(
        """
        SELECT s.id FROM submissions s JOIN invoices i ON i.id = s.invoice_id
        WHERE s.outcome = 'ON_HOLD' AND i.status = 'ON_HOLD'
          AND s.id = (SELECT MAX(s2.id) FROM submissions s2
                      WHERE s2.invoice_id = s.invoice_id AND s2.outcome IS NOT NULL
                        AND s2.outcome <> 'DUPLICATE_BLOCKED')
        ORDER BY s.id
        """
    ).fetchall()
    return [r["id"] for r in rows]


def load_case(conn: sqlite3.Connection, submission_id: int, policy: Policy) -> ReviewCase | None:
    """The review case for a queued submission, or None if it isn't waiting for review."""
    if submission_id not in queue(conn):
        return None
    s = conn.execute(
        "SELECT s.*, i.data_json FROM submissions s JOIN invoices i ON i.id = s.invoice_id "
        "WHERE s.id = ?",
        (submission_id,),
    ).fetchone()
    invoice = Invoice.model_validate_json(s["invoice_json"] or s["data_json"])
    findings = [
        dict(f) | {"evidence": json.loads(f["evidence_json"] or "{}")}
        for f in conn.execute("SELECT * FROM findings WHERE submission_id = ?", (submission_id,))
    ]
    codes = {f["code"] for f in findings if f["action"] != Action.INFO}
    currency = (invoice.currency or "USD").upper()
    case = ReviewCase(
        submission_id=submission_id,
        invoice_id=s["invoice_id"],
        file=s["source_path"],
        invoice=invoice,
        gate=s["gate"],
        findings=findings,
        reasons=[f for f in findings if Action(f["action"]) in BLOCKING],
        currency=currency,
        pay_amount=invoice.total,
        confirmations=[CONFIRMATIONS[c] for c in CONFIRMATIONS if c in codes],
        high_risk=bool(
            {f["code"] for f in findings if Action(f["action"]) in BLOCKING} & HIGH_RISK
        ),
    )

    def block(reason: str) -> ReviewCase:
        case.can_approve, case.approve_blocked = False, reason
        return case

    if not invoice.vendor_name or invoice.total is None or invoice.total <= 0:
        return block("It can't be paid without a vendor and a positive total.")
    if "stale_revision" in codes:
        return block("A newer version of this invoice is on file; review that one instead.")
    if currency != "USD":
        case.fx_rate = policy.fx_rates_to_usd.get(currency)

    pending = conn.execute(
        "SELECT status FROM payments WHERE invoice_id = ? AND status <> 'COMPLETED'",
        (s["invoice_id"],),
    ).fetchone()
    if pending:
        return block(
            f"An earlier payment attempt is {pending['status']}; reconcile it with the bank first."
        )

    if "revision_of_paid_invoice" in codes:
        paid = _paid_before(conn, s["fingerprint"])
        owed = invoice.total - paid
        case.pay_difference = True
        if owed <= 0:
            return block(
                f"Nothing more is owed: ${paid:,.2f} was already paid on the earlier version."
            )
        case.pay_amount = owed
        case.pay_explainer = (
            f"An earlier version was already paid (${paid:,.2f}), so approving pays only the "
            f"${owed:,.2f} difference."
        )
    return case


def _paid_before(conn: sqlite3.Connection, fingerprint: str | None) -> Decimal:
    rows = conn.execute(
        "SELECT p.amount FROM payments p JOIN invoices i ON i.id = p.invoice_id "
        "WHERE i.fingerprint = ? AND p.status = 'COMPLETED'",
        (fingerprint,),
    ).fetchall()
    return sum((Decimal(r["amount"]) for r in rows), Decimal("0"))


def resolve(
    conn: sqlite3.Connection,
    submission_id: int,
    action: ReviewAction,
    *,
    note: str,
    reviewer: str,
    policy: Policy,
    fx_rate: Decimal | None = None,
    confirmed: Iterable[str] = (),
    pay_fn: Callable = mock_payment,
) -> ReviewResult:
    """Record a person's decision on a held invoice and act on it."""
    case = load_case(conn, submission_id, policy)
    if case is None:
        raise ReviewError("This invoice is no longer waiting for review.")
    note, reviewer = note.strip(), reviewer.strip() or "reviewer"
    if not note:
        raise ReviewError("Add a note explaining the decision; it goes in the audit trail.")

    notes: list[str] = []
    paid: Decimal | None = None
    if action == "approve":
        if not case.can_approve:
            raise ReviewError(case.approve_blocked or "This invoice can't be approved.")
        missing = [c for c in case.confirmations if c not in set(confirmed)]
        if missing:
            raise ReviewError("Confirm each check before approving: " + " ".join(missing))
        if case.currency != "USD":
            if fx_rate is None or fx_rate <= 0:
                raise ReviewError(f"Enter the {case.currency} to USD exchange rate.")
            notes.append(f"Exchange rate {case.currency}→USD {fx_rate} set by {reviewer}.")
        s = conn.execute(
            "SELECT fingerprint, content_hash FROM submissions WHERE id = ?", (submission_id,)
        ).fetchone()
        payment = pay_invoice(
            conn,
            invoice_id=case.invoice_id,
            fingerprint=s["fingerprint"],
            content_hash=s["content_hash"],
            vendor=case.invoice.vendor_name,
            amount=_usd_total(case, fx_rate),  # a revision's difference is taken off here
            pay_fn=pay_fn,
            pay_difference=case.pay_difference,
        )
        notes.append(payment.message)
        outcome = Status.PAID if payment.settled else Status.ON_HOLD
        paid = payment.amount if payment.settled else None
        message = payment.message if payment.settled else f"Not paid: {payment.message}"
    elif action == "reject":
        outcome, message = Status.REJECTED, "Rejected; the invoice won't be paid."
    elif action == "note":
        outcome, message = Status.ON_HOLD, "Note saved; the invoice stays on hold."
    else:
        raise ReviewError(f"Unknown review action: {action}")
    notes += [f"Confirmed: {c}" for c in confirmed if c in case.confirmations]

    decision = {"approve": "APPROVE", "reject": "REJECT", "note": "NOTE"}[action]
    conn.execute(
        "INSERT INTO decisions (submission_id, gate, decision, reasoning, recommended_action, "
        "vendor_message, notes_json, critic_json, approver) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            submission_id,
            case.gate,
            decision,
            note,
            None,
            None,
            json.dumps(notes),
            "[]",
            f"human:{reviewer}",
        ),
    )
    conn.execute("UPDATE submissions SET outcome = ? WHERE id = ?", (outcome.value, submission_id))
    conn.execute(
        "UPDATE invoices SET status = ?, updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now') "
        "WHERE id = ? AND status <> ?",
        (outcome.value, case.invoice_id, Status.PAID.value),
    )
    conn.execute(
        "INSERT INTO audit_events (run_id, submission_id, node, event, payload_json) "
        "VALUES (?, ?, 'review', ?, ?)",
        (
            f"review-{datetime.now(UTC):%Y%m%dT%H%M%SZ}",
            submission_id,
            decision,
            json.dumps({"reviewer": reviewer, "outcome": outcome.value, "paid": paid}, default=str),
        ),
    )
    conn.commit()
    return ReviewResult(outcome, message, paid)


def _usd_total(case: ReviewCase, fx_rate: Decimal | None) -> Decimal | None:
    """The full invoice total in USD; pay_invoice subtracts what was already paid."""
    total = case.invoice.total
    if total is None or case.currency == "USD":
        return total
    rate = fx_rate or case.fx_rate
    return (total * rate).quantize(CENTS) if rate else None


def reviews(conn: sqlite3.Connection, submission_id: int) -> list[dict]:
    """People's decisions on a submission, oldest first."""
    return [
        {
            "reviewer": r["approver"].removeprefix("human:"),
            "decision": r["decision"],
            "note": r["reasoning"],
            "notes": json.loads(r["notes_json"] or "[]"),
            "at": r["created_at"],
        }
        for r in conn.execute(
            "SELECT * FROM decisions WHERE submission_id = ? AND approver LIKE 'human:%' "
            "ORDER BY id",
            (submission_id,),
        )
    ]


def describe_reason(f: dict) -> str:
    return f"{title(f['code'])}: {f['message']}"
