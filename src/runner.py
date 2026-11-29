"""Run the pipeline from the dashboard: the same services main.py builds, with a
step callback for live progress and the LLM mode reported back."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from src.config import ROOT, Settings, load_policy
from src.db import connect, init_db, reset_db
from src.llm.client import LLMClient
from src.observability import RunLogger, new_run_id
from src.pipeline import ProcessResult, State, build_graph, make_services, process_file

UPLOAD_DIR = ROOT / "data" / "uploads"


@dataclass
class RunReport:
    results: list[ProcessResult] = field(default_factory=list)
    mode: str = "replay"
    cache_misses: int = 0
    errors: list[str] = field(default_factory=list)


def run_files(
    db_path: Path | str,
    paths: list[Path],
    *,
    reset: bool = False,
    on_step: Callable[[Path, str, State], None] | None = None,
    on_done: Callable[[Path, ProcessResult], None] | None = None,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
) -> RunReport:
    policy = load_policy()
    settings = settings or Settings.from_env()
    conn = connect(db_path)
    try:
        reset_db(conn) if reset else init_db(conn)
        logger = RunLogger(new_run_id(), conn, stream=None)
        client = llm or LLMClient(settings, policy.llm, on_event=logger.llm_event)
        svc = make_services(conn, policy, client, logger)
        graph = build_graph(svc)
        report = RunReport(mode=settings.mode)
        for path in paths:
            step = (lambda node, state, p=path: on_step(p, node, state)) if on_step else None
            with contextlib.redirect_stdout(io.StringIO()):  # mock_payment prints
                result = process_file(svc, graph, path, step)
            report.results.append(result)
            report.cache_misses += result.llm.get("cache_misses", 0)
            if on_done:
                on_done(path, result)
        logger.close()
        return report
    finally:
        conn.close()


def save_upload(name: str, data: bytes) -> Path:
    """Store an uploaded invoice under data/uploads, keeping its name unless a
    different file already has it."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe = Path(name).name or "invoice"
    path = UPLOAD_DIR / safe
    if path.exists() and path.read_bytes() != data:
        path = UPLOAD_DIR / f"{path.stem}_{hashlib.sha256(data).hexdigest()[:8]}{path.suffix}"
    path.write_bytes(data)
    return path


def model_info(settings: Settings | None = None) -> dict:
    """What the agents run on: the mode, models, and what the replay cache was recorded with."""
    settings = settings or Settings.from_env()
    models, latest, entries = set(), None, 0
    root = Path(settings.cache_dir)
    if root.is_dir():
        for path in root.glob("*/*.json"):
            try:
                record = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                continue
            entries += 1
            if record.get("model"):
                models.add(record["model"])
            at = record.get("recorded_at")
            if at and (latest is None or at > latest):
                latest = at
    host = None
    if settings.base_url:
        host = settings.base_url.split("//")[-1].split("/")[0]
    return {
        "mode": settings.mode,
        "has_key": bool(settings.api_key),
        "model": settings.model,
        "model_fast": settings.model_fast,
        "host": host,
        "cache_entries": entries,
        "cache_models": sorted(models),
        "cache_recorded": datetime.fromisoformat(latest).strftime("%d %b %Y") if latest else None,
    }
