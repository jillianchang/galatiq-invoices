"""Human review of held invoices (src/review.py), on a copy of the oracle batch run."""

from decimal import Decimal

import pytest

from src.config import ROOT, load_policy
from src.dashboard_data import detail, inbox
from src.db import connect
from src.review import ReviewError, load_case, queue, resolve
from src.runner import run_files
from tests.fakes import FakeOpenAI, make_client
from tests.oracle import Oracle

POLICY = load_policy()


class Bank:
    def __init__(self):
        self.calls = []

    def __call__(self, vendor, amount):
        self.calls.append((vendor, amount))
        return {"status": "success"}


@pytest.fixture
def conn(batch_copy):
    c = connect(batch_copy)
    yield c
    c.close()


def sub_id(conn, file):
    return next(r["id"] for r in inbox(conn) if r["file"] == file)


def decide(conn, file, action="approve", note="checked", **kw):
    kw.setdefault("pay_fn", Bank())
    return resolve(conn, sub_id(conn, file), action, note=note, reviewer="Jo", policy=POLICY, **kw)


def test_queue_is_the_latest_held_submission_of_each_invoice(conn):
    files = {r["id"]: r["file"] for r in inbox(conn)}
    held = {r["file"] for r in inbox(conn) if r["outcome"] == "ON_HOLD"}
    assert {files[i] for i in queue(conn)} == held
    # 1012.txt duplicates the held 1012.pdf: the PDF stays in the queue, once.
    assert "invoice_1012.pdf" in held and "invoice_1012.txt" not in held


def test_approving_a_revision_pays_only_the_difference(conn):
    case = load_case(conn, sub_id(conn, "invoice_1004_revised.json"), POLICY)
    assert case.can_approve and case.pay_difference
    assert case.pay_amount == Decimal("4050.00")
    assert "only the $4,050.00 difference" in case.pay_explainer

    bank = Bank()
    result = decide(conn, "invoice_1004_revised.json", pay_fn=bank, confirmed=case.confirmations)
    assert result.outcome == "PAID" and result.paid == Decimal("4050.00")
    assert bank.calls == [("Precision Parts Ltd.", Decimal("4050.00"))]

    d = detail(conn, sub_id(conn, "invoice_1004_revised.json"))
    assert d.reviews[0]["reviewer"] == "Jo" and d.reviews[0]["decision"] == "APPROVE"
    assert d.headline == "Paid by Jo: checked"
    assert d.decision["approver"] == "agent"  # the agent's decision is kept alongside
    # Once decided it leaves the queue, and a second approval is refused.
    assert sub_id(conn, "invoice_1004_revised.json") not in queue(conn)
    with pytest.raises(ReviewError, match="no longer waiting"):
        decide(conn, "invoice_1004_revised.json")
    assert len(bank.calls) == 1


def test_a_note_is_required(conn):
    with pytest.raises(ReviewError, match="Add a note"):
        decide(conn, "invoice_1002.txt", note="   ")


def test_risky_findings_need_explicit_confirmation(conn):
    case = load_case(conn, sub_id(conn, "invoice_1012.pdf"), POLICY)
    assert case.high_risk and any("contact we already had" in c for c in case.confirmations)
    bank = Bank()
    with pytest.raises(ReviewError, match="Confirm each check"):
        decide(conn, "invoice_1012.pdf", pay_fn=bank)
    assert bank.calls == []
    result = decide(conn, "invoice_1012.pdf", pay_fn=bank, confirmed=case.confirmations)
    assert result.outcome == "PAID"


def test_non_usd_needs_the_reviewers_rate(conn):
    case = load_case(conn, sub_id(conn, "invoice_1014.xml"), POLICY)
    assert case.currency == "EUR" and case.fx_rate == Decimal("1.08")
    assert case.usd_amount(Decimal("1.1")) == Decimal("4537.50")
    with pytest.raises(ReviewError, match="exchange rate"):
        decide(conn, "invoice_1014.xml")
    bank = Bank()
    result = decide(conn, "invoice_1014.xml", pay_fn=bank, fx_rate=Decimal("1.1"))
    assert result.paid == Decimal("4537.50") and bank.calls[0][1] == Decimal("4537.50")
    d = detail(conn, sub_id(conn, "invoice_1014.xml"))
    assert any("1.1 set by Jo" in n for n in d.reviews[0]["notes"])


def test_reject_and_note(conn):
    result = decide(conn, "invoice_2001_injection.txt", "reject", note="injection")
    assert result.outcome == "REJECTED"
    status = conn.execute(
        "SELECT i.status FROM invoices i JOIN submissions s ON s.invoice_id = i.id "
        "WHERE s.source_path = 'invoice_2001_injection.txt'"
    ).fetchone()[0]
    assert status == "REJECTED"

    noted = decide(conn, "invoice_1016.json", "note", note="asked purchasing")
    assert noted.outcome == "ON_HOLD"
    assert sub_id(conn, "invoice_1016.json") in queue(conn)
    d = detail(conn, sub_id(conn, "invoice_1016.json"))
    assert d.reviews[0]["decision"] == "NOTE" and d.who == "the VP agent and critic"


def test_rejection_log_shows_the_latest_decision_once(conn):
    decide(conn, "invoice_1016.json", "note", note="asked purchasing")
    decide(conn, "invoice_1016.json", "reject", note="not ordered")
    rows = conn.execute(
        "SELECT decision, approver FROM rejection_log WHERE source_path = 'invoice_1016.json'"
    ).fetchall()
    assert [tuple(r) for r in rows] == [("REJECT", "human:Jo")]


def test_audit_trail_records_the_review(conn):
    decide(conn, "invoice_2001_injection.txt", "reject", note="injection")
    d = detail(conn, sub_id(conn, "invoice_2001_injection.txt"))
    assert d.timeline[-1]["node"] == "review" and d.timeline[-1]["reviewer"] == "Jo"


def test_runner_reports_each_step(tmp_path):
    client, _, _ = make_client(tmp_path, FakeOpenAI(responder=Oracle()), mode="live")
    seen = []
    report = run_files(
        tmp_path / "r.db",
        [ROOT / "data" / "invoices" / "invoice_1001.txt"],
        on_step=lambda path, node, state: seen.append(node),
        llm=client,
        settings=client.settings,
    )
    assert report.results[0].outcome == "PAID"
    assert seen == ["ingest", "validate", "gate", "approve", "pay", "finalize"]
