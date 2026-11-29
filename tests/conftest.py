"""Shared fixtures."""

import shutil

import pytest

from evals import run as evals
from evals.truth import INVOICE_DIR
from src.config import load_policy
from src.pipeline import list_invoices
from tests.fakes import FakeOpenAI, make_client
from tests.oracle import Oracle


@pytest.fixture(scope="session")
def batch_db(tmp_path_factory):
    """All sample invoices processed in order with the oracle LLM (no network).
    Treat as read-only; copy it with `batch_copy` to change it."""
    tmp = tmp_path_factory.mktemp("batch")
    router = evals.EventRouter()
    client, _, _ = make_client(tmp, FakeOpenAI(responder=Oracle()), mode="live")
    client._on_event = router
    evals.run_scenario(
        "batch",
        list_invoices(INVOICE_DIR),
        client=client,
        router=router,
        policy=load_policy(),
        out_dir=tmp / "out",
        eval_id="shared",
        pay_fn=lambda vendor, amount: {"status": "success"},
    )
    return tmp / "out" / "dbs" / "batch.db"


@pytest.fixture
def batch_copy(batch_db, tmp_path):
    """A writable copy of the batch database."""
    path = tmp_path / "batch.db"
    shutil.copy(batch_db, path)
    return path
