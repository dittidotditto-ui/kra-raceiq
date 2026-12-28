"""
Automated KRA Race Data Collector for Windows Task Scheduler.

Usage:
    python collector/collect.py --days 7
    python collector/collect.py --days 30 --ping-render https://kra-raceiq.onrender.com

Reads your saved KRA_API_KEY from environment or data/config.json,
syncs newly finished KRA races (including sectional/corner fields where available)
into data/kra_history.db, retrains the ML ensemble, and writes a timestamped log
under collector/logs/.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import httpx

from src.kra_api import fetch_historical_results_range, today_kst
from src.model import train_model
from src.storage import (
    get_saved_api_key,
    get_synced_date_meets,
    grade_pending_predictions,
    init_db,
    log_sync,
    upsert_race_results,
)

LOG_DIR = Path(__file__).resolve().parent / "logs"


def _setup_logger() -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"collect_{today_kst().strftime('%Y%m%d')}.log"
    logger = logging.getLogger("kra_collector")
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


async def run_collection(days: int, ping_render: str | None) -> int:
    logger = _setup_logger()
    init_db()
    api_key = os.environ.get("KRA_API_KEY", "").strip() or get_saved_api_key()
    if not api_key:
        logger.error("No KRA API key found. Set KRA_API_KEY env var or save it in the web UI first.")
        return 1

    logger.info("Starting KRA historical sync (last %d days)...", days)
    skip_pairs = get_synced_date_meets()
    rows, summary = await fetch_historical_results_range(
        api_key=api_key,
        days_back=days,
        meets=[1, 2, 3],
        skip_pairs=skip_pairs,
    )
    saved = upsert_race_results(rows) if rows else 0
    races_added = len({r["race_id"] for r in rows}) if rows else 0
    log_sync(
        sync_type=f"collector_{days}d",
        races_added=races_added,
        entries_added=saved,
        date_from=summary.get("date_from", ""),
        date_to=summary.get("date_to", ""),
        status="ok",
    )
    graded = grade_pending_predictions()
    logger.info("Sync complete: +%d races (+%d entries), graded %d pending predictions.", races_added, saved, graded)

    if races_added > 0 or not (ROOT_DIR / "models" / "kra_model.joblib").exists():
        logger.info("Retraining KRA RaceIQ ensemble model...")
        bundle = train_model(save=True)
        m = bundle.metrics
        logger.info(
            "Retrain complete: %d races | OOF Win %.1f%% | Place %.1f%% | LogLoss %.4f",
            bundle.training_summary["total_races"],
            m["top1_win_accuracy"],
            m["top1_place_accuracy"],
            m["win_log_loss"],
        )
    else:
        logger.info("No new races added; skipping retrain.")

    if ping_render:
        url = ping_render.rstrip("/") + "/api/cron/sync"
        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(url, json={"days_back": min(days, 7)})
                logger.info("Pinged Render %s -> HTTP %d", url, resp.status_code)
        except Exception as exc:
            logger.warning("Render ping failed: %s", exc)

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="KRA RaceIQ Automated Collector")
    parser.add_argument("--days", type=int, default=7, help="Days back to sync (default: 7)")
    parser.add_argument(
        "--ping-render",
        type=str,
        default=os.environ.get("RENDER_URL", "").strip() or None,
        help="Optional Render app URL to trigger /api/cron/sync",
    )
    args = parser.parse_args()
    code = asyncio.run(run_collection(days=args.days, ping_render=args.ping_render))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
