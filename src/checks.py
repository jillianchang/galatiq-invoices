"""Plain-English view of the checks: what each one does, and how an invoice fared.

The rules only report problems, so a clean invoice has no findings. This
registry lists every check the pipeline runs, so a reviewer can see what was
checked and passed, not just what failed. Every finding code belongs to
exactly one check (tests enforce it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from src.config import Policy
from src.schemas import Action

# Short, plain titles for each finding code, as a reviewer would say it.
TITLES: dict[str, str] = {
    "missing_vendor": "No vendor named",
    "nonpositive_quantity": "Zero or negative quantity",
    "missing_total": "No total stated",
    "line_math_mismatch": "Line amounts don't add up",
    "subtotal_mismatch": "Subtotal doesn't match the lines",
    "tax_mismatch": "Tax doesn't match the rate",
    "total_mismatch": "Total doesn't add up",
    "missing_due_date": "No due date",
    "unparseable_due_date": "Due date can't be read",
    "missing_invoice_number": "No invoice number",
    "incomplete_line_item": "Line item missing a quantity or price",
    "extraction_failed": "Couldn't read the invoice",
    "no_catalog_items": "None of the items are in our catalog",
    "unknown_item": "Item not in our catalog",
    "stock_exceeded": "Order larger than available stock",
    "price_over_catalog": "Price above catalog",
    "billed_sample_or_replacement": "Samples or replacements billed",
    "over_threshold": "Over the approval threshold",
    "near_threshold": "Just under the approval threshold",
    "non_usd_currency": "Not in US dollars",
    "terms_due_mismatch": "Due date doesn't match the payment terms",
    "reprocessed_submission": "Same file processed before",
    "duplicate": "Duplicate of an invoice on file",
    "revision_of_paid_invoice": "Revision of an invoice already paid",
    "stale_revision": "Older version arrived after a newer one",
    "supersedes_unpaid_invoice": "Replaces an unpaid earlier version",
    "corrected_resubmission": "Corrected version of a returned invoice",
    "vendor_lookalike": "Vendor name imitates one on file",
    "split_invoice": "Looks like one purchase split in two",
    "vendor_identity_change": "Vendor says its name changed",
    "payment_pressure": "Pressure to pay quickly",
    "prompt_injection": "Text trying to steer the approval",
    "self_verification": "Claims to be already verified",
    "hidden_text": "Hidden text in the PDF",
    "fraud_pattern": "Fraud pattern",
    "suspected_fraud": "Suspected fraud",
    "suspicious_vendor_address": "Implausible vendor address",
    "bank_detail_change": "Bank details changed",
    "other_concern": "Other concern",
    "investigation_incomplete": "Investigation didn't finish",
}

BLOCKING = {Action.DUPLICATE, Action.REJECT, Action.RETURN, Action.HOLD}
NOTABLE = {Action.SCRUTINY, Action.WARN}

CheckStatus = Literal["blocked", "flagged", "passed", "skipped"]


@dataclass(frozen=True)
class Check:
    key: str
    name: str
    codes: tuple[str, ...]
    kind: Literal["rules", "history", "text", "agent"] = "rules"

    def describe(self, policy: Policy) -> str:
        a, t = policy.approval, policy.price_tolerance
        return {
            "details": "The invoice names a vendor, invoice number, total and a readable due "
            "date, and every line has a positive quantity and a price.",
            "math": "Line amounts, subtotal, tax and shipping add up to the stated total, "
            "to the cent.",
            "stock": "Every item is in our inventory, and the quantities, summed per item, "
            "fit the stock we have.",
            "prices": f"Unit prices are within {t.silent_pct:.0%} of catalog (up to "
            f"{t.warn_with_reason_pct:.0%} with a stated reason), and samples or replacements "
            "aren't billed.",
            "threshold": f"Totals over ${a.threshold_usd:,.0f} get the critic's extra "
            f"scrutiny. Totals within {a.near_threshold_pct:.0%} under it are flagged, and so "
            f"are invoices from one vendor within {a.split_window_days} days that only go over "
            "it together: splitting a purchase is a way around approval.",
            "currency": "The invoice is in US dollars.",
            "terms": f"The due date matches the payment terms, within "
            f"{policy.terms_tolerance_days} days.",
            "history": "This invoice, or another version of it, hasn't already been paid, "
            "processed or replaced, and the vendor isn't a near-copy of one on file.",
            "text": "The text has no pressure to pay, no change of vendor identity, no "
            "instructions aimed at an automated approver, no claim to be already verified, "
            "and nothing hidden from a person reading it.",
            "agent": "The investigator agent looked up the vendor's history and the items "
            "for fraud signals the rules can't see.",
        }[self.key]


CHECKS: tuple[Check, ...] = (
    Check(
        "details",
        "Required details",
        (
            "extraction_failed",
            "missing_vendor",
            "missing_invoice_number",
            "missing_total",
            "missing_due_date",
            "unparseable_due_date",
            "incomplete_line_item",
            "nonpositive_quantity",
        ),
    ),
    Check(
        "math",
        "Math",
        ("line_math_mismatch", "subtotal_mismatch", "tax_mismatch", "total_mismatch"),
    ),
    Check("stock", "Catalog and stock", ("no_catalog_items", "unknown_item", "stock_exceeded")),
    Check("prices", "Prices", ("price_over_catalog", "billed_sample_or_replacement")),
    Check(
        "threshold",
        "Approval threshold",
        ("over_threshold", "near_threshold", "split_invoice"),
    ),
    Check("currency", "Currency", ("non_usd_currency",)),
    Check("terms", "Dates and terms", ("terms_due_mismatch",)),
    Check(
        "history",
        "Payment history",
        (
            "duplicate",
            "revision_of_paid_invoice",
            "stale_revision",
            "supersedes_unpaid_invoice",
            "corrected_resubmission",
            "reprocessed_submission",
            "vendor_lookalike",
        ),
        kind="history",
    ),
    Check(
        "text",
        "Warning signs in the text",
        (
            "vendor_identity_change",
            "payment_pressure",
            "prompt_injection",
            "self_verification",
            "hidden_text",
            "fraud_pattern",
        ),
        kind="text",
    ),
    Check(
        "agent",
        "Investigator agent",
        (
            "suspected_fraud",
            "suspicious_vendor_address",
            "bank_detail_change",
            "other_concern",
            "investigation_incomplete",
        ),
        kind="agent",
    ),
)


@dataclass
class CheckResult:
    check: Check
    description: str
    status: CheckStatus
    findings: list[dict]  # finding rows (code, action, message, evidence, source)


def title(code: str) -> str:
    return TITLES.get(code, code.replace("_", " ").capitalize())


def check_results(
    findings: list[dict],
    policy: Policy,
    *,
    extraction_failed: bool = False,
    investigator_ran: bool = True,
) -> list[CheckResult]:
    """Every check with its status for one invoice. When extraction failed the rules
    don't run (only the raw-text signals do); the investigator can be skipped too."""
    out = []
    for check in CHECKS:
        mine = [f for f in findings if f["code"] in check.codes]
        actions = {Action(f["action"]) for f in mine}
        if actions & BLOCKING:
            status: CheckStatus = "blocked"
        elif actions & NOTABLE:
            status = "flagged"
        elif (check.kind == "agent" and not investigator_ran) or (
            extraction_failed and check.kind != "text" and check.key != "details"
        ):
            status = "skipped"
        else:
            status = "passed"
        out.append(CheckResult(check, check.describe(policy), status, mine))
    return out
