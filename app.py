"""Acme Corp accounts-payable dashboard.

    streamlit run app.py        (or: make dashboard)

- Inbox: what's waiting on you, and everything the agents handled.
- An invoice's page: the case file (what each check, agent and person did), the
  document, and, if it's on hold, your decision: approve, reject, or keep on hold.
- Process: run a sample or uploaded invoice with live progress, or replay them all.
- Evals: how a run scored against expected outcomes and hand-checked extractions.

Viewing is read-only. The only writes are a person's review decisions
(src/review.py, through the same idempotent payment as the pipeline) and runs
started from Process. Set INVOICE_DB to use another database, e.g. an eval run's
evals/results/<id>/dbs/batch.db.
"""

from __future__ import annotations

import os

import streamlit as st

from src.config import load_policy
from src.dashboard_data import connect_readonly, has_history, inventory
from src.db import connect, reset_db
from src.review import queue
from src.runner import model_info
from src.ui.components import money
from src.ui.evals_page import evals_page
from src.ui.pages import Ctx, case_page, inbox_page, process_page
from src.ui.theme import inject

st.set_page_config(page_title="Acme Payables", page_icon="🧾", layout="wide")
inject()

policy = load_policy()
st.session_state.setdefault("db_path", os.environ.get("INVOICE_DB", "inventory.db"))
st.session_state.setdefault("reviewer", "AP reviewer")


@st.cache_data(ttl=300)
def _model_info() -> dict:
    return model_info()


def _waiting(db_path: str) -> int:
    if not os.path.isfile(db_path):
        return 0
    conn = connect_readonly(db_path)
    try:
        return len(queue(conn)) if has_history(conn) else 0
    finally:
        conn.close()


# ---------- sidebar ----------

with st.sidebar:
    st.markdown("### Acme Payables")
    st.caption("Invoices read, checked and decided by agents; the hard calls come to you.")
    st.text_input("Your name", key="reviewer", help="Recorded with your review decisions.")

    info = _model_info()
    st.markdown('<div class="label" style="margin-top:12px">Model</div>', unsafe_allow_html=True)
    if info["mode"] == "replay":
        recorded = ", ".join(info["cache_models"]) or "no recordings"
        st.write("Replay of recorded model calls")
        st.caption(
            f"{info['cache_entries']} calls recorded with {recorded}"
            + (f" on {info['cache_recorded']}" if info["cache_recorded"] else "")
            + ". Runs offline and free."
        )
    else:
        st.write(f"{'Live' if info['mode'] == 'live' else 'Live, recording'}: {info['model']}")
        st.caption(
            f"Fast tier {info['model_fast']}" + (f" via {info['host']}" if info["host"] else "")
        )

    db_path = st.session_state["db_path"]
    if os.path.isfile(db_path):
        conn = connect_readonly(db_path)
        stock = inventory(conn)
        conn.close()
        if stock:
            st.markdown(
                '<div class="label" style="margin-top:12px">Inventory</div>',
                unsafe_allow_html=True,
            )
            for row in stock:
                price = money(row["unit_price"]) if row["unit_price"] else "no price"
                st.caption(f"{row['item']}: {row['stock']} in stock · {price}")

    with st.expander("Data"):
        st.text_input("Database", key="db_path", help="SQLite file written by the pipeline.")
        with st.popover("Reset demo data…"):
            st.write("Clears every processed invoice, payment and review in this database.")
            if st.button("Clear history", type="primary"):
                conn = connect(st.session_state["db_path"])
                reset_db(conn)
                conn.close()
                st.session_state["flash"] = ("ok", "Demo data reset.")
                st.rerun()

# ---------- pages ----------

pages: dict = {}
ctx = Ctx(
    db_path=st.session_state["db_path"],
    policy=policy,
    reviewer=st.session_state["reviewer"],
    pages=pages,
)
waiting = _waiting(ctx.db_path)
pages["inbox"] = st.Page(
    lambda: inbox_page(ctx),
    title=f"Inbox ({waiting})" if waiting else "Inbox",
    icon="📥",
    url_path="inbox",
    default=True,
)
pages["process"] = st.Page(lambda: process_page(ctx), title="Process", icon="▶️", url_path="process")
pages["evals"] = st.Page(evals_page, title="Evals", icon="📊", url_path="evals")
pages["case"] = st.Page(
    lambda: case_page(ctx), title="Invoice", icon="🧾", url_path="invoice", visibility="hidden"
)
st.navigation(list(pages.values()), position="top").run()
