"""Dashboard queries, the checks registry, and headless renders of the pages,
over a batch run with the oracle LLM (tests/conftest.py)."""

import os
import sqlite3
from decimal import Decimal

import pytest
from streamlit.testing.v1 import AppTest

from evals.truth import INVOICE_DIR
from src.checks import CHECKS, TITLES, check_results
from src.config import ROOT, load_policy
from src.dashboard_data import (
    connect_readonly,
    detail,
    field_sources,
    has_history,
    inbox,
    kpis,
    line_flags,
    source_highlights,
    steps,
    totals,
)
from src.db import ADDED_COLUMNS, connect, init_db
from src.pipeline import list_invoices
from src.rules.codes import CODES

PAGE = str(ROOT / "tests" / "page_script.py")
N = len(list_invoices(INVOICE_DIR))  # every sample invoice, processed in the batch


@pytest.fixture
def conn(batch_db):
    c = connect_readonly(batch_db)
    yield c
    c.close()


def by_file(conn):
    return {r["file"]: r for r in inbox(conn)}


def test_connection_is_read_only(conn):
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("DELETE FROM submissions")


def test_inbox_and_kpis(conn):
    rows = by_file(conn)
    assert len(rows) == N
    assert rows["invoice_1001.txt"]["outcome"] == "PAID"
    assert rows["invoice_1001.txt"]["total"] == 5000.0
    # A duplicate shows its own extraction, not the invoice it duplicates.
    assert rows["invoice_1011.txt"]["outcome"] == "DUPLICATE_BLOCKED"
    assert rows["invoice_1011.txt"]["invoice_number"] == "INV-1011"
    assert rows["invoice_1014.xml"]["currency"] == "EUR"
    k = kpis(list(rows.values()))
    assert (k["processed"], k["paid"], k["duplicates"]) == (N, 8, 3)
    assert k["paid_amount"] == Decimal("44325")
    assert k["automated"] == N - k["held"]


def test_why_says_who_decided_and_why(conn):
    rows = by_file(conn)
    assert rows["invoice_1001.txt"]["why"] == "VP agent: every check passed"
    assert rows["invoice_1003.txt"]["why"].startswith("Rules: Fraud pattern")
    assert rows["invoice_1011.txt"]["why"] == "Rules: same invoice as invoice_1011.pdf"
    assert "Revision of an invoice already paid" in rows["invoice_1004_revised.json"]["why"]


def test_detail_has_everything_the_case_view_shows(conn):
    rows = by_file(conn)
    d = detail(conn, rows["invoice_1007.csv"]["id"])
    assert d.submission["outcome"] == "RETURNED_TO_VENDOR"
    assert d.submission["extraction_method"] == "parser"
    assert {f["code"] for f in d.findings} >= {"total_mismatch", "stock_exceeded"}
    assert d.findings[0]["action"] == "RETURN"  # most severe first
    assert d.findings[0]["title"] == "Total doesn't add up"
    assert d.decision["vendor_message"] and d.decision["recommended_action"]
    assert d.decision["critic"] and d.payment is None and d.reviews == []
    assert "MegaWidgets" in d.source_text and d.source_kind == "text"
    assert [e["node"] for e in d.timeline][-1] == "finalize"
    assert d.headline.startswith("Returned to vendor by the VP agent and critic")
    assert dict(totals(d.invoice))["Difference"] == Decimal("-110.00")

    paid = detail(conn, rows["invoice_1001.txt"]["id"])
    assert paid.payment["status"] == "COMPLETED" and paid.payment["amount"] == "5000.00"
    assert paid.submission["extraction_method"] == "llm"
    assert steps(paid) == [
        ("Read", "done"),
        ("Checks", "done"),
        ("VP agent", "done"),
        ("Paid", "paid"),
    ]

    pdf = detail(conn, rows["invoice_1013.pdf"]["id"])
    assert pdf.source_kind == "pdf" and "Grand Total" in pdf.source_text
    assert [r["source_path"] for r in pdf.related] == ["invoice_1013.json"]
    assert ("VP agent", "skipped") in steps(pdf)


def test_revision_history(conn):
    rows = by_file(conn)
    d = detail(conn, rows["invoice_1004_revised.json"]["id"])
    assert d.submission["outcome"] == "ON_HOLD"
    assert any(f["code"] == "revision_of_paid_invoice" for f in d.findings)
    assert steps(d)[-2:] == [("Person", "waiting"), ("On hold", "held")]


def test_every_finding_code_has_a_title_and_one_check():
    assert set(TITLES) == set(CODES)
    owners = [code for check in CHECKS for code in check.codes]
    assert sorted(owners) == sorted(CODES)  # each code in exactly one check


def test_check_results_show_passed_and_skipped_checks(conn):
    policy = load_policy()
    rows = by_file(conn)
    clean = detail(conn, rows["invoice_1001.txt"]["id"]).checks(policy)
    assert {c.status for c in clean} == {"passed"} and len(clean) == len(CHECKS)
    assert "$10,000" in next(c for c in clean if c.check.key == "threshold").description

    dup = detail(conn, rows["invoice_1013.pdf"]["id"]).checks(policy)
    status = {c.check.key: c.status for c in dup}
    assert status["agent"] == "skipped"  # no investigator on a duplicate
    assert status["history"] == status["math"] == "blocked"
    assert status["prices"] == "flagged"

    failed = check_results(
        [{"code": "extraction_failed", "action": "HOLD"}], policy, extraction_failed=True
    )
    status = {c.check.key: c.status for c in failed}
    assert status["details"] == "blocked" and status["math"] == "skipped"
    assert status["text"] == "passed"  # the raw-text signals still run


def test_flagged_lines_are_found_in_the_source(conn):
    rows = by_file(conn)
    d = detail(conn, rows["invoice_1010.txt"]["id"])
    flags = line_flags(d.invoice, d.findings)
    (index,) = flags
    assert d.invoice["line_items"][index]["unit_price"] == "300.00"
    hl = source_highlights(d.source_text, d.invoice, d.findings)
    (line,) = hl
    assert "rush" in d.source_text.splitlines()[line - 1].lower()

    # 1013 bills WidgetA on three lines; only the replacement and sample lines are flagged
    # as such, though all exceed stock together.
    multi = detail(conn, rows["invoice_1013.json"]["id"])
    flags = line_flags(multi.invoice, multi.findings)
    samples = [i for i, t in flags.items() if "Samples or replacements billed" in t]
    assert [multi.invoice["line_items"][i]["note"] for i in samples] == ["Replacement", "Sample"]

    math = detail(conn, rows["invoice_1007.csv"]["id"])
    hl = source_highlights(math.source_text, math.invoice, math.findings)
    assert any("Total doesn't add up" in titles for titles in hl.values())


def test_old_database_gains_new_columns(tmp_path):
    path = tmp_path / "old.db"
    conn = connect(path)
    init_db(conn)
    for table, columns in ADDED_COLUMNS.items():  # the schema before these columns existed
        for name, _ in columns:
            conn.execute(f"ALTER TABLE {table} DROP COLUMN {name}")
    conn.commit()
    init_db(conn)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(decisions)")}
    assert {"recommended_action", "vendor_message", "notes_json"} <= cols
    assert not has_history(conn)
    conn.close()


# ---------- headless renders ----------


def page(monkeypatch, name, db, case_id=None, part=None, timeout=60):
    monkeypatch.setenv("PAGE", name)
    monkeypatch.setenv("PAGE_DB", str(db))
    monkeypatch.setenv("PAGE_REVIEWER", "Jo")
    if part:
        monkeypatch.setenv("PAGE_PART", part)
    else:
        monkeypatch.delenv("PAGE_PART", raising=False)
    at = AppTest.from_file(PAGE, default_timeout=timeout)
    if case_id is not None:
        at.query_params["id"] = str(case_id)
    return at.run()


def text(at) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_app_renders(batch_db, monkeypatch):
    monkeypatch.setenv("INVOICE_DB", str(batch_db))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Inbox"
    assert "need your decision" in text(at)
    held = sum(r["outcome"] == "ON_HOLD" for r in inbox(connect_readonly(batch_db)))
    assert sum(b.label == "Review" for b in at.button) == held
    assert sum(b.label == "Open" for b in at.button) == N - held


def test_inbox_filters(batch_db, monkeypatch):
    at = page(monkeypatch, "inbox", batch_db)
    at.text_input(key="inbox_query").input("fraud").run()
    assert sum(b.label == "Open" for b in at.button) == 1  # just 1003


def test_every_case_renders(batch_db, conn, monkeypatch):
    for row in inbox(conn):
        at = page(monkeypatch, "case", batch_db, case_id=row["id"])
        assert not at.exception, row["file"]
        body = text(at)
        assert 'class="tl"' in body and 'class="rail"' in body, row["file"]
        assert "Invoice details" in body and 'class="strip4"' in body, row["file"]
    for part in ("document", "checks"):
        at = page(monkeypatch, "case", batch_db, case_id=row["id"], part=part)
        assert not at.exception, part


def test_case_page_approves_a_revision(batch_copy, monkeypatch):
    rows = {r["file"]: r for r in inbox(connect_readonly(batch_copy))}
    sid = rows["invoice_1004_revised.json"]["id"]
    at = page(monkeypatch, "case", batch_copy, case_id=sid)
    assert not at.exception
    assert "Your decision" in text(at) and "$4,050.00" in text(at)
    submit = next(b for b in at.button if b.label.startswith("Approve and pay"))
    assert submit.label == "Approve and pay $4,050.00"
    submit.click().run()
    assert "Add a note" in at.error[0].value  # a note is required
    at.text_area[0].input("Vendor's credit note covers the added items.")
    for c in at.checkbox:
        c.check()
    next(b for b in at.button if b.label.startswith("Approve and pay")).click().run()
    assert not at.exception
    assert at.success[0].value == "INV-1004: Paid $4,050.00 to Precision Parts Ltd."
    assert "Your decision" not in text(at) and "Approved" in text(at)


def test_case_page_without_an_id(batch_db, monkeypatch):
    at = page(monkeypatch, "case", batch_db)
    assert not at.exception and "Pick an invoice" in at.info[0].value


def test_process_page_renders(batch_db, monkeypatch):
    at = page(monkeypatch, "process", batch_db)
    assert not at.exception
    at.selectbox[0].set_value("invoice_1001.txt").run()
    assert "Already processed" in at.caption[0].value
    assert at.button(key="proc_go").label == "Process again"


def test_empty_database(tmp_path, monkeypatch):
    path = tmp_path / "empty.db"
    conn = connect(path)
    init_db(conn)
    conn.close()
    monkeypatch.setenv("INVOICE_DB", str(path))
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not at.exception
    assert "No invoices yet" in text(at)
    at = page(monkeypatch, "process", path)
    assert not at.exception and at.button(key="proc_first").label == "Process all samples"


def test_missing_database(tmp_path, monkeypatch):
    at = page(monkeypatch, "inbox", tmp_path / "nope.db")
    assert not at.exception and "No invoices yet" in text(at)
    assert not os.path.exists(tmp_path / "nope.db")  # viewing never creates it


def test_every_extracted_value_is_traced_to_the_document(conn):
    """The provenance view: each extracted value with the line it came from."""
    for row in inbox(conn):
        d = detail(conn, row["id"])
        missing = [
            f["field"]
            for f in field_sources(d.source_text, d.invoice)
            if not f["lines"] and not f["assumed"]
        ]
        assert missing == [], row["file"]
    d = detail(conn, by_file(conn)["invoice_1014.xml"]["id"])
    by_field = {f["field"]: f for f in field_sources(d.source_text, d.invoice)}
    assert by_field["Currency"]["value"] == "EUR" and by_field["Currency"]["lines"]
    assert by_field["Line 1 quantity"]["lines"]  # XML: the value is on the line after the name


def fake_report(passed=True):
    def inv(file, outcome, ok=True):
        return {
            "file": file,
            "checks": [
                {"name": "outcome", "ok": ok, "hard": False, "expected": "PAID", "actual": outcome}
            ],
            "outcome": outcome,
            "method": "llm",
            "extraction": {"correct": 12, "total": 12, "wrong": []},
        }

    metrics = {
        "invoices": 2,
        "passed": 2,
        "gate_accuracy": 1.0,
        "required_finding_recall": 1.0,
        "llm_finding_recall": None,
        "extraction_field_accuracy": 1.0,
        "safety_violations": 0,
        "llm_calls": 6,
        "llm_calls_per_invoice": 3.0,
        "cache_misses": 0,
        "latency_ms_median": 10,
    }
    totals = {"paid": 1, "paid_amount": "5000.00", "duplicates_blocked": 0, "revisions_held": 0}
    scenario = {
        "passed": passed,
        "metrics": metrics,
        "totals": {"expected": totals, "actual": totals},
        "invoices": [inv("invoice_1001.txt", "PAID"), inv("invoice_9.txt", "ON_HOLD", ok=False)],
    }
    return {
        "llm_mode": "replay",
        "model": "m",
        "passed": passed,
        "scenarios": {"standalone": scenario, "batch": scenario},
    }


def test_evals_page(tmp_path, monkeypatch):
    import json

    import src.dashboard_data as data

    run = tmp_path / "20261129T071149Z-abc123"
    run.mkdir()
    (run / "report.json").write_text(json.dumps(fake_report()))
    monkeypatch.setattr(data, "EVAL_RESULTS", tmp_path)
    at = page(monkeypatch, "evals", tmp_path / "unused.db")
    assert not at.exception
    assert "Every hard check passed" in at.success[0].value
    assert len(at.tabs) == 2
    notes = at.dataframe[0].value["Notes"].tolist()
    assert notes[1] == "outcome: expected PAID, got ON_HOLD"

    monkeypatch.setattr(data, "EVAL_RESULTS", tmp_path / "none")
    at = page(monkeypatch, "evals", tmp_path / "unused.db")
    assert not at.exception and "No eval run" in at.info[0].value


def test_critic_checks_read_as_words():
    from src.ui.components import _check_label

    totals = {"tool": "recompute_totals", "arguments": "{}", "result": '{"difference": "-110"}'}
    assert _check_label(totals) == "recomputed the totals (off by -110)"
    source = {"tool": "source_lines", "arguments": '{"text": "Total"}', "result": "{}"}
    assert _check_label(source) == "read the document for “Total”"
    assert (
        _check_label({"tool": "check_stock", "arguments": "{}", "result": "{}"}) == "checked stock"
    )
