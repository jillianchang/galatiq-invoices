"""Renders one dashboard page on its own, for AppTest (tests/test_dashboard.py).

PAGE picks the page: inbox, process, or case (the invoice in the `id` query
param); PAGE_PART=document or checks renders just that part of a case.
PAGE_DB is the database.
"""

import os

import streamlit as st

from src.config import load_policy
from src.ui.pages import Ctx, case_page, inbox_page, process_page
from src.ui.theme import inject

inject()
pages = {k: st.Page(lambda: None, title=k, url_path=k) for k in ("inbox", "process", "case")}
ctx = Ctx(os.environ["PAGE_DB"], load_policy(), os.environ.get("PAGE_REVIEWER", "Tester"), pages)
part = os.environ.get("PAGE_PART")
if part:
    from src.dashboard_data import connect_readonly, detail
    from src.ui.components import checklist_html, render_document

    d = detail(connect_readonly(ctx.db_path), int(st.query_params["id"]))
    if part == "document":
        render_document(d, key="t")
    else:
        st.markdown(checklist_html(d.checks(ctx.policy)), unsafe_allow_html=True)
else:
    from src.ui.evals_page import evals_page

    pages_by_name = {"inbox": inbox_page, "process": process_page, "case": case_page}
    if os.environ["PAGE"] == "evals":
        evals_page()
    else:
        pages_by_name[os.environ["PAGE"]](ctx)
