"""History checks against earlier runs (D9, PLAN.md section 11).

- Same raw file content as before: a rerun. Processed normally; the payment
  step is idempotent.
- Same invoice (vendor + number) with the same normalized content from a
  different file: a duplicate (e.g. 1011.pdf then 1011.txt).
- Same invoice with different content: a revision, handled by what happened
  to the original (paid -> hold with delta; returned -> expected fix;
  otherwise the revision supersedes it).

The fingerprint excludes the total, so a duplicate with an altered amount is
still caught. Content is compared on normalized fields, not raw bytes, so PDF
and TXT versions of one invoice match.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from decimal import Decimal

from src.normalize import _VENDOR_SUFFIXES, normalize_vendor
from src.rules.codes import finding
from src.schemas import Finding, Invoice, Status

CENTS = Decimal("0.01")


def fingerprint(invoice: Invoice) -> str | None:
    vendor = normalize_vendor(invoice.vendor_name)
    if not vendor or not invoice.invoice_number:
        return None
    return f"{vendor}|{invoice.invoice_number}"


def _num(value: Decimal | None, money: bool = False) -> str | None:
    if value is None:
        return None
    return str(value.quantize(CENTS)) if money else format(value.normalize(), "f")


def content_hash(invoice: Invoice) -> str:
    lines = sorted(
        [
            li.sku or re.sub(r"[^a-z0-9]", "", (li.raw_name or "").lower()),
            _num(li.quantity),
            _num(li.unit_price, money=True),
        ]
        for li in invoice.line_items
    )
    canonical = {
        "vendor": normalize_vendor(invoice.vendor_name),
        "number": invoice.invoice_number,
        "total": _num(invoice.total, money=True),
        "lines": lines,
    }
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def revision_number(revision: str | None) -> int:
    """None -> 0, 'R1' -> 1, 'Rev 2' -> 2, 'B' -> 2."""
    if not revision:
        return 0
    digits = re.findall(r"\d+", revision)
    if digits:
        return int(digits[-1])
    letters = re.findall(r"[A-Za-z]", revision.replace("Rev", "").replace("rev", ""))
    return ord(letters[-1].upper()) - ord("A") + 1 if letters else 0


def check_history(conn: sqlite3.Connection, invoice: Invoice, raw_hash: str) -> list[Finding]:
    rerun = conn.execute(
        "SELECT source_path, created_at, outcome FROM submissions "
        "WHERE raw_hash = ? AND outcome IS NOT NULL ORDER BY id DESC LIMIT 1",
        (raw_hash,),
    ).fetchone()
    if rerun:
        return [
            finding(
                "reprocessed_submission",
                f"This exact file was processed before ({rerun['source_path']} at "
                f"{rerun['created_at']}, outcome {rerun['outcome']}). It is processed again; "
                "the payment step will not pay twice.",
                dict(rerun),
            )
        ]

    fp = fingerprint(invoice)
    if fp is None:
        return []
    priors = conn.execute(
        """SELECT i.id, i.content_hash, i.status, i.total, i.revision, i.created_at,
                  (SELECT s.source_path FROM submissions s WHERE s.invoice_id = i.id
                   ORDER BY s.id LIMIT 1) AS source_path
           FROM invoices i
           WHERE i.fingerprint = ? AND i.status <> ?
           ORDER BY i.id DESC""",
        (fp, Status.SUPERSEDED.value),
    ).fetchall()
    if not priors:
        return []

    new_hash = content_hash(invoice)
    same = next((p for p in priors if p["content_hash"] == new_hash), None)
    if same:
        return [
            finding(
                "duplicate",
                f"Same invoice as {same['source_path']} (processed {same['created_at']}, "
                f"status {same['status']}). Payment is blocked to avoid paying twice.",
                {
                    "of_file": same["source_path"],
                    "of_invoice_id": same["id"],
                    "prior_status": same["status"],
                },
            )
        ]

    latest = priors[0]
    evidence = {
        "prior_file": latest["source_path"],
        "prior_invoice_id": latest["id"],
        "prior_status": latest["status"],
        "prior_total": latest["total"],
        "new_total": str(invoice.total) if invoice.total is not None else None,
    }
    if revision_number(invoice.revision) < revision_number(latest["revision"]):
        return [
            finding(
                "stale_revision",
                f"An older version of this invoice arrived after a newer one "
                f"({latest['source_path']}, revision {latest['revision']}).",
                evidence,
            )
        ]
    if latest["status"] == Status.PAID.value:
        delta = (invoice.total or Decimal(0)) - Decimal(latest["total"] or 0)
        return [
            finding(
                "revision_of_paid_invoice",
                f"Revision of an invoice already paid ({latest['source_path']}, "
                f"${Decimal(latest['total'] or 0):,.2f}). The new total is "
                f"${invoice.total or 0:,.2f}, a change of ${delta:,.2f}; only the difference "
                "could be owed.",
                {**evidence, "delta": str(delta)},
            )
        ]
    if latest["status"] == Status.RETURNED_TO_VENDOR.value:
        return [
            finding(
                "corrected_resubmission",
                f"Corrected version of {latest['source_path']}, which was returned to the vendor; "
                "processed as the replacement.",
                evidence,
            )
        ]
    return [
        finding(
            "supersedes_unpaid_invoice",
            f"Replaces the unpaid earlier version {latest['source_path']} "
            f"(status {latest['status']}), which will be marked superseded.",
            evidence,
        )
    ]


# ---------- lookalike vendors and split invoices (D24) ----------

# Characters that look alike in print or are typed to pass as each other.
_FOLD = str.maketrans({"0": "o", "1": "i", "|": "i", "l": "i", "5": "s"})


def vendor_skeleton(name: str | None) -> str | None:
    """A comparison key that ignores lookalike characters: 'Widgets lnc.', 'W1dgets Inc'
    and 'Widgets Inc.' all become 'widgets'. Suffixes are compared folded too, so 'Ltd'
    and 'lnc' are still recognized as suffixes."""
    if not name:
        return None

    def fold(word: str) -> str:
        return word.replace("rn", "m").replace("vv", "w").translate(_FOLD)

    suffixes = {fold(x) for x in _VENDOR_SUFFIXES}
    words = [fold(w) for w in re.sub(r"[^a-z0-9| ]", " ", name.lower()).split()]
    while len(words) > 1 and words[-1] in suffixes:
        words.pop()
    return " ".join(words) or None


def check_vendor_lookalike(
    conn: sqlite3.Connection, invoice: Invoice, similarity: Decimal
) -> list[Finding]:
    """A vendor name that is almost, but not exactly, one already on file."""
    import difflib

    norm = normalize_vendor(invoice.vendor_name)
    skeleton = vendor_skeleton(invoice.vendor_name)
    if not norm or not skeleton:
        return []
    rows = conn.execute(
        "SELECT vendor_norm, data_json, invoice_number_norm FROM invoices "
        "WHERE vendor_norm IS NOT NULL AND vendor_norm <> ? ORDER BY id",
        (norm,),
    ).fetchall()
    best = None
    for r in rows:
        known_name = json.loads(r["data_json"]).get("vendor_name") or r["vendor_norm"]
        known = vendor_skeleton(known_name) or ""
        ratio = 1.0 if known == skeleton else difflib.SequenceMatcher(None, skeleton, known).ratio()
        if ratio >= float(similarity) and (best is None or ratio > best[0]):
            best = (ratio, known_name, r["invoice_number_norm"])
    if best is None:
        return []
    ratio, known_name, number = best
    return [
        finding(
            "vendor_lookalike",
            f"The vendor name {invoice.vendor_name!r} looks like {known_name!r}, a vendor already "
            "on file, but isn't the same. A near-copy of a known vendor's name is a common way "
            "to divert a payment.",
            {
                "vendor": invoice.vendor_name,
                "looks_like": known_name,
                "known_invoice": number,
                "similarity": round(ratio, 3),
            },
        )
    ]


def check_split_invoice(
    conn: sqlite3.Connection, invoice: Invoice, threshold: Decimal, window_days: int
) -> list[Finding]:
    """Invoices from one vendor, close together, each under the approval threshold but
    together over it: a purchase split to avoid approval."""
    from datetime import date

    norm = normalize_vendor(invoice.vendor_name)
    fp = fingerprint(invoice)
    total = invoice.total
    if not norm or total is None or invoice.invoice_date is None:
        return []
    if (invoice.currency or "USD").upper() != "USD" or total >= threshold:
        return []
    priors = []
    for r in conn.execute(
        "SELECT fingerprint, data_json, status FROM invoices WHERE vendor_norm = ? "
        "AND fingerprint <> ? AND status NOT IN (?, ?) ORDER BY id",
        (norm, fp or "", Status.SUPERSEDED.value, Status.REJECTED.value),
    ):
        data = json.loads(r["data_json"])
        when, amount = data.get("invoice_date"), data.get("total")
        if not when or amount is None or (data.get("currency") or "USD").upper() != "USD":
            continue
        amount = Decimal(str(amount))
        if amount >= threshold:
            continue
        if abs((date.fromisoformat(when) - invoice.invoice_date).days) <= window_days:
            priors.append((data.get("invoice_number"), when, amount, r["status"]))
    combined = total + sum((a for _, _, a, _ in priors), Decimal(0))
    if not priors or combined <= threshold:
        return []
    names = ", ".join(
        f"{n} ({w}, ${a:,.2f}, {s.lower().replace('_', ' ')})" for n, w, a, s in priors
    )
    return [
        finding(
            "split_invoice",
            f"With {names} from the same vendor within {window_days} days, the combined total is "
            f"${combined:,.2f}, over the ${threshold:,.0f} approval threshold that each invoice "
            "stays under. Splitting one purchase is a way around approval.",
            {
                "related": [
                    {"invoice": n, "date": w, "total": str(a), "status": s} for n, w, a, s in priors
                ],
                "combined": str(combined),
                "threshold": str(threshold),
            },
        )
    ]
