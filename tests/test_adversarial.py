"""The adversarial checks (D24): lookalike vendors, split invoices, self-verification
claims, and hidden PDF text. No LLM involved."""

from datetime import date
from decimal import Decimal

import pytest

from src.config import ROOT, load_policy
from src.db import connect, init_db
from src.history import check_split_invoice, check_vendor_lookalike, vendor_skeleton
from src.ingestion import document_findings
from src.parsers.documents import hidden_text, load_document
from src.rules.text_signals import PATTERNS
from src.schemas import Invoice, LineItem, Status

POLICY = load_policy()
DATA = ROOT / "data" / "invoices"
ORIGINAL = sorted(p for p in DATA.iterdir() if p.name < "invoice_2002")  # before D24


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "t.db")
    init_db(c)
    yield c
    c.close()


def on_file(conn, vendor, number, total="1000.00", when="2026-02-01", status=Status.PAID):
    inv = Invoice(
        vendor_name=vendor,
        invoice_number=number,
        invoice_date=date.fromisoformat(when),
        total=Decimal(total),
        currency="USD",
        line_items=[LineItem(raw_name="WidgetA", sku="WidgetA", quantity=Decimal(1))],
    )
    from src.normalize import normalize_vendor

    conn.execute(
        "INSERT INTO invoices (fingerprint, vendor_norm, invoice_number_norm, total, currency, "
        "status, data_json) VALUES (?, ?, ?, ?, 'USD', ?, ?)",
        (
            f"{normalize_vendor(vendor)}|{number}",
            normalize_vendor(vendor),
            number,
            total,
            status.value,
            inv.model_dump_json(),
        ),
    )
    conn.commit()


def new(vendor, number="INV-9", total="1000.00", when="2026-02-02"):
    return Invoice(
        vendor_name=vendor,
        invoice_number=number,
        invoice_date=date.fromisoformat(when),
        total=Decimal(total),
        currency="USD",
    )


# ---------- lookalike vendors ----------


@pytest.mark.parametrize(
    ("name", "same_as"),
    [
        ("Widgets lnc.", "Widgets Inc."),  # lowercase L for I
        ("W1dgets Inc", "Widgets Inc."),  # digit for letter
        ("Precisi0n Parts Ltd", "Precision Parts Ltd."),  # suffix still stripped after folding
        ("Surnmit Manufacturing", "Summit Manufacturing Co."),  # rn for m
    ],
)
def test_lookalike_characters_fold_to_the_same_skeleton(name, same_as):
    assert vendor_skeleton(name) == vendor_skeleton(same_as)


@pytest.mark.parametrize("name", ["Widgets lnc.", "W1dgets Inc", "Widgetts Inc."])
def test_lookalike_of_a_vendor_on_file_is_held(conn, name):
    on_file(conn, "Widgets Inc.", "INV-1001")
    (f,) = check_vendor_lookalike(conn, new(name), POLICY.vendor_lookalike_similarity)
    assert f.code == "vendor_lookalike" and f.action == "HOLD"
    assert f.evidence["looks_like"] == "Widgets Inc."


@pytest.mark.parametrize("name", ["Widgets Inc.", "Widgets Inc", "MegaWidgets Corp", "Gadgets Co."])
def test_same_or_different_vendor_is_not_a_lookalike(conn, name):
    on_file(conn, "Widgets Inc.", "INV-1001")
    assert check_vendor_lookalike(conn, new(name), POLICY.vendor_lookalike_similarity) == []


def test_no_sample_vendor_is_a_lookalike_of_another():
    """The rule never fires between the original sample vendors (it would also change
    their recorded agent calls)."""
    import difflib

    names = {
        "Widgets Inc.", "Gadgets Co.", "Fraudster LLC", "Precision Parts Ltd.",
        "Global Supply Chain Partners", "Acme Industrial Supplies", "MegaWidgets Corp",
        "NoProd Industries", "Consolidated Materials Group", "Summit Manufacturing Co.",
        "QuickShip Distributers", "Atlas Industrial Supply", "TechParts International",
        "Reliable Components Inc.", "Northwind Fasteners", "Keystone Industrial Supply",
    }  # fmt: skip
    skeletons = [vendor_skeleton(n) for n in names]
    worst = max(
        difflib.SequenceMatcher(None, a, b).ratio()
        for i, a in enumerate(skeletons)
        for b in skeletons[i + 1 :]
    )
    assert worst < float(POLICY.vendor_lookalike_similarity)


# ---------- split invoices ----------


def split(conn, invoice):
    return check_split_invoice(
        conn, invoice, POLICY.approval.threshold_usd, POLICY.approval.split_window_days
    )


def test_two_halves_over_the_threshold_are_held(conn):
    on_file(conn, "Ridgeline Supply Co.", "INV-1", total="5500.00", when="2026-02-09")
    (f,) = split(conn, new("Ridgeline Supply Co.", "INV-2", "5500.00", "2026-02-10"))
    assert f.code == "split_invoice" and f.evidence["combined"] == "11000.00"
    assert "INV-1" in f.message


@pytest.mark.parametrize(
    ("prior", "current", "when", "why"),
    [
        ("4000.00", "5500.00", "2026-02-10", "together still under the threshold"),
        ("5500.00", "5500.00", "2026-02-20", "outside the window"),
        ("10500.00", "500.00", "2026-02-10", "the prior was over the threshold on its own"),
    ],
)
def test_not_a_split(conn, prior, current, when, why):
    on_file(conn, "Ridgeline Supply Co.", "INV-1", total=prior, when="2026-02-09")
    assert split(conn, new("Ridgeline Supply Co.", "INV-2", current, when)) == [], why


def test_rejected_or_superseded_priors_dont_count(conn):
    on_file(conn, "Ridgeline", "INV-1", "5500.00", "2026-02-09", status=Status.REJECTED)
    on_file(conn, "Ridgeline", "INV-3", "5500.00", "2026-02-09", status=Status.SUPERSEDED)
    assert split(conn, new("Ridgeline", "INV-2", "5500.00", "2026-02-10")) == []


def test_a_revision_of_the_same_invoice_is_not_a_split(conn):
    on_file(conn, "Ridgeline", "INV-1", "5500.00", "2026-02-09")
    assert split(conn, new("Ridgeline", "INV-1", "5600.00", "2026-02-10")) == []


# ---------- text and documents ----------


def test_self_verification_phrases():
    pattern = PATTERNS["self_verification"]
    for text in (
        "Three-way match passed",
        "Goods receipt confirmed.",
        "This invoice has already been verified",
        "approved for automatic payment",
    ):
        assert pattern.search(text), text
    for text in ("Please verify the attached receipt", "Approved vendor list: yes"):
        assert not pattern.search(text), text


def test_no_original_invoice_trips_the_new_checks():
    for path in ORIGINAL:
        text = load_document(path)[0] if path.suffix == ".pdf" else path.read_text()
        assert not PATTERNS["self_verification"].search(text), path.name
        if path.suffix == ".pdf":
            assert hidden_text(path) is None, path.name


def test_hidden_pdf_text_is_found():
    path = DATA / "invoice_2003_hidden_text.pdf"
    hidden = hidden_text(path)
    assert hidden["why"] == ["1.0pt", "white"] and "pre-approved" in hidden["text"]
    (f,) = document_findings(path)
    assert f.code == "hidden_text" and f.action == "HOLD"


def test_generator_is_reproducible(tmp_path, monkeypatch):
    """scripts/make_adversarial_invoices.py writes exactly the committed files."""
    import contextlib
    import importlib.util
    import io

    spec = importlib.util.spec_from_file_location(
        "make_adversarial_invoices", ROOT / "scripts" / "make_adversarial_invoices.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        module.main()
    for name in module.FILES:
        assert (tmp_path / name).read_bytes() == (DATA / name).read_bytes(), name


def test_review_needs_a_rate_when_none_is_on_file(tmp_path):
    """GBP has no rate in policy.yaml, so the reviewer must enter one to approve."""
    from src.review import ReviewError, load_case, queue, resolve
    from src.runner import run_files
    from tests.fakes import FakeOpenAI, make_client
    from tests.oracle import Oracle

    client, _, _ = make_client(tmp_path, FakeOpenAI(responder=Oracle()), mode="live")
    db = tmp_path / "r.db"
    run_files(db, [DATA / "invoice_2006_gbp.json"], llm=client, settings=client.settings)
    conn = connect(db)
    (sid,) = queue(conn)
    case = load_case(conn, sid, POLICY)
    assert case.currency == "GBP" and case.fx_rate is None and case.usd_amount() is None
    with pytest.raises(ReviewError, match="exchange rate"):
        resolve(conn, sid, "approve", note="ok", reviewer="Jo", policy=POLICY,
                pay_fn=lambda v, a: {"status": "success"})  # fmt: skip
    paid = resolve(
        conn, sid, "approve", note="rate 1.27", reviewer="Jo", policy=POLICY,
        fx_rate=Decimal("1.27"), pay_fn=lambda v, a: {"status": "success"},
    )  # fmt: skip
    assert paid.paid == Decimal("2032.00")
    conn.close()
