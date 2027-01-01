"""
FastAPI backend for KRA RaceIQ — Korean Horse Racing Prediction System.

Supports:
- Real KRA Open API (data.go.kr) historical result sync + incremental SQLite storage
- Automatic retrain when today's finished races arrive, keeping next week's predictions fresh
- Full real race-day schedule loading (Seoul, Busan-Gyeongnam, Jeju)
- Real historical CSV bulk import & single racecard CSV upload
- Interactive What-If simulation & demo fallback mode
"""

from __future__ import annotations

import asyncio
import io
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .demo_data import TRACK_CONDITION_EN, TRACKS, generate_demo_dataset
from .kra_api import KRAOpenAPIClient, get_upcoming_kra_dates, today_kst
from .model import ModelBundle, load_or_train_model, predict_race, train_model
from .storage import (
    get_graded_predictions,
    get_history_stats,
    get_saved_api_key,
    get_synced_date_meets,
    init_db,
    load_config,
    load_real_history_df,
    log_sync,
    save_config,
    save_prediction_log,
    upsert_race_results,
)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

_state: dict[str, Any] = {
    "bundle": None,
    "demo_races": [],
    "live_races": [],
    "active_race_mode": "demo",  # "live" or "demo"
    "syncing": False,
    "last_sync_error": "",
    "using_cached_races": False,
    "auto_sync_task": None,
}


def _get_bundle() -> ModelBundle:
    if _state["bundle"] is None:
        init_db()
        _, upcoming = generate_demo_dataset()
        _state["demo_races"] = upcoming
        _state["bundle"] = load_or_train_model()
    return _state["bundle"]


async def _run_sync_and_retrain(
    service_key: str | None,
    start_date: str,
    end_date: str,
    meets: list[int] | None = None,
    note: str = "manual_sync",
    max_calls: int = 220,
    retrain: bool = True,
) -> dict[str, Any]:
    client = KRAOpenAPIClient(service_key=service_key or None)
    already_synced = get_synced_date_meets()
    rows, api_calls = await client.fetch_results_range(
        start_date=start_date,
        end_date=end_date,
        meets=meets or [1, 2, 3],
        skip_pairs=already_synced,
        max_calls=max_calls,
    )
    remaining_pairs = int(getattr(client, "last_remaining_pairs", 0))
    saved = upsert_race_results(rows)
    log_sync(start_date, end_date, saved["races_saved"], saved["rows_saved"], note=note)

    retrained = False
    stats = get_history_stats()
    if retrain and stats["total_races"] >= 3:
        real_df = load_real_history_df()
        # Run CPU-bound training in a worker thread so FastAPI /health and /api/status never freeze
        bundle = await asyncio.to_thread(train_model, real_df, True, "real")
        _state["bundle"] = bundle
        retrained = True
    else:
        bundle = _get_bundle()

    # Also attempt to refresh the next upcoming (not-yet-finished) real KRA race day automatically
    loaded_upcoming = 0
    if retrain:
        finished_dates = {d for d, _ in get_synced_date_meets()}
        upcoming_dates = get_upcoming_kra_dates(days_ahead=10)
        ordered_dates = [d for d in upcoming_dates if d["rc_date"] not in finished_dates] + [
            d for d in upcoming_dates if d["rc_date"] in finished_dates
        ]
        for d_info in ordered_dates[:4]:
            try:
                sched = await client.fetch_day_schedule(rc_date=d_info["rc_date"], meet=None)
                if sched:
                    _state["live_races"] = sched
                    _state["active_race_mode"] = "live"
                    loaded_upcoming = len(sched)
                    break
            except Exception:
                continue

    return {
        "status": "synced",
        "start_date": start_date,
        "end_date": end_date,
        "api_calls": api_calls,
        "remaining_pairs": remaining_pairs,
        "races_synced": saved["races_saved"],
        "rows_synced": saved["rows_saved"],
        "retrained_on_real_data": retrained,
        "upcoming_races_loaded": loaded_upcoming,
        "history_stats": stats,
        "metrics": bundle.metrics,
        "feature_importances": bundle.feature_importances,
        "training_summary": bundle.training_summary,
    }


async def _auto_sync_loop() -> None:
    """
    Background loop: when auto_sync_enabled is true and a KRA API key is configured,
    checks every 30 minutes for newly finished races (last 3 days including today),
    updates SQLite, retrains the ML model, and refreshes upcoming racecards.
    """
    while True:
        await asyncio.sleep(1800)  # 30 minutes
        try:
            cfg = load_config()
            if not cfg.get("auto_sync_enabled"):
                continue
            key = get_saved_api_key()
            if not key:
                continue
            today = today_kst()
            start = (today - timedelta(days=3)).strftime("%Y%m%d")
            end = today.strftime("%Y%m%d")
            await _run_sync_and_retrain(key, start, end, [1, 2, 3], note="auto_sync")
        except Exception:
            # Never crash the background task on transient network/API errors
            continue


async def _bootstrap_cloud_sync() -> None:
    """
    When deployed to the cloud with KRA_API_KEY and AUTO_SYNC_ON_START=true:
    1) Immediately load the next upcoming real KRA race day (~1s) so users never see old demo dates.
    2) Then sync the last 90 days of real KRA results and retrain the model on real data.
    """
    _state["syncing"] = True
    try:
        key = get_saved_api_key()
        if not key:
            return
        client = KRAOpenAPIClient(service_key=key)
        # Step 1: Load next un-finished real upcoming race day immediately (<1-2s)
        finished_dates = {d for d, _ in get_synced_date_meets()}
        upcoming_dates = get_upcoming_kra_dates(days_ahead=10)
        ordered_dates = [d for d in upcoming_dates if d["rc_date"] not in finished_dates] + [
            d for d in upcoming_dates if d["rc_date"] in finished_dates
        ]
        for d_info in ordered_dates[:4]:
            try:
                sched = await client.fetch_day_schedule(rc_date=d_info["rc_date"], meet=None)
                if sched:
                    _state["live_races"] = sched
                    _state["active_race_mode"] = "live"
                    break
            except Exception:
                continue

        # Step 2: Quota-safe initial historical sync & retrain on real data
        # Default 60 days (~55 API calls, ~300+ races) so Render redeploys never burn the 1,000/day free quota.
        # Users can pull 1-3 years via the UI Sync buttons (or set SYNC_STARTUP_DAYS env var).
        stats = get_history_stats()
        today = today_kst()
        target_days = min(max(int(os.getenv("SYNC_STARTUP_DAYS", "60")), 30), 1095)
        _state["last_sync_error"] = ""
        if stats["total_races"] < 10:
            s1 = (today - timedelta(days=target_days)).strftime("%Y%m%d")
            e1 = today.strftime("%Y%m%d")
            await _run_sync_and_retrain(key, s1, e1, [1, 2, 3], note=f"startup_{target_days}d", max_calls=90)
        else:
            s1 = (today - timedelta(days=7)).strftime("%Y%m%d")
            e1 = today.strftime("%Y%m%d")
            await _run_sync_and_retrain(key, s1, e1, [1, 2, 3], note="startup_auto_sync", max_calls=40)
    except Exception as exc:
        _state["last_sync_error"] = str(exc)
        return
    finally:
        _state["syncing"] = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    _get_bundle()
    # Enable auto-sync automatically if requested via env var (e.g. cloud deployment)
    if os.getenv("AUTO_SYNC_DEFAULT_ENABLED", "").lower() in ("1", "true", "yes"):
        cfg = load_config()
        if "auto_sync_enabled" not in cfg:
            save_config({"auto_sync_enabled": True})

    task = asyncio.create_task(_auto_sync_loop())
    _state["auto_sync_task"] = task

    if os.getenv("AUTO_SYNC_ON_START", "").lower() in ("1", "true", "yes"):
        asyncio.create_task(_bootstrap_cloud_sync())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(
    title="KRA RaceIQ — Korea Horse Racing Predictor",
    description="ML-powered Win/Top-3 probability & value betting analytics for Seoul, Busan-Gyeongnam, and Jeju tracks.",
    version="2.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---- Pydantic Schemas ----

class RunnerInput(BaseModel):
    chul_no: int = Field(..., ge=1, le=20)
    hr_no: str = ""
    hr_name: str
    sire_name: str = ""
    running_style: str = ""
    ord1c: int | None = None
    ord2c: int | None = None
    ord3c: int | None = None
    ord4c: int | None = None
    training_score: float = 70.0
    age: int = 4
    sex: str = "수"
    rating: int = 50
    wg_budam: float = 54.0
    wg_hr: float = 480.0
    wg_diff: int = 0
    jk_name: str = ""
    tr_name: str = ""
    win_odds: float | None = None


class PredictRaceRequest(BaseModel):
    race_id: str = "custom"
    rc_date: str = "20261226"
    meet: int = Field(1, ge=1, le=4)
    rc_no: int = Field(1, ge=1, le=15)
    rc_dist: int = Field(1200, ge=400, le=3000)
    grade: str = "국5등급"
    weather: str = "맑음"
    track_cond: str = "양호"
    moisture_pct: int = 7
    entries: list[RunnerInput]


class KRAFetchRequest(BaseModel):
    service_key: str = ""
    rc_date: str
    meet: int = Field(1, ge=1, le=4)
    rc_no: int = Field(1, ge=1, le=15)


class KRAScheduleRequest(BaseModel):
    service_key: str = ""
    rc_date: str
    meet: int | None = None


class KRASyncRequest(BaseModel):
    service_key: str = ""
    days_back: int | None = None
    start_date: str | None = None
    end_date: str | None = None
    meets: list[int] = [1, 2, 3, 4]
    retrain: bool = True
    max_calls: int = 220


class SaveKeyRequest(BaseModel):
    service_key: str


class AutoSyncConfigRequest(BaseModel):
    enabled: bool


# ---- Routes ----

@app.api_route("/", methods=["GET", "HEAD"])
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    bundle = _get_bundle()
    cfg = load_config()
    saved_key = get_saved_api_key()
    is_real_model = bundle.training_summary.get("data_source") == "real"
    return {
        "status": "ready",
        "tracks": list(TRACKS.values()),
        "metrics": bundle.metrics,
        "real_metrics_ready": is_real_model,
        "real_data_only": bool(saved_key),
        "feature_importances": bundle.feature_importances,
        "training_summary": bundle.training_summary,
        "history_stats": get_history_stats(),
        "has_saved_kra_key": bool(saved_key),
        "auto_sync_enabled": bool(cfg.get("auto_sync_enabled", False)),
        "active_race_mode": _state["active_race_mode"],
        "syncing": bool(_state["syncing"]),
        "last_sync_error": _state.get("last_sync_error", ""),
        "using_cached_races": bool(_state["using_cached_races"]),
        "live_races_count": len(_state["live_races"]),
        "upcoming_kra_dates": get_upcoming_kra_dates(days_ahead=14),
        "graded_predictions": get_graded_predictions(limit=20),
    }


@app.api_route("/api/cron/sync", methods=["GET", "POST"])
async def external_cron_sync(secret: str = "", days_back: int = 7) -> dict[str, Any]:
    """
    External cron trigger (e.g., cron-job.org or GitHub Actions) for reliable
    evening + race-morning sync independent of Render's ephemeral in-memory loop.
    """
    expected = os.getenv("CRON_SECRET", "").strip()
    if expected and secret != expected:
        raise HTTPException(status_code=403, detail="Invalid cron secret.")
    key = get_saved_api_key()
    if not key:
        raise HTTPException(status_code=400, detail="Missing KRA_API_KEY.")
    today = today_kst()
    start = (today - timedelta(days=max(1, min(days_back, 365)))).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    return await _run_sync_and_retrain(key, start, end, [1, 2, 3], note="external_cron")


@app.post("/api/kra/refresh-morning")
async def refresh_morning_racecards(req: SaveKeyRequest) -> dict[str, Any]:
    """
    Stage 2 (Race-Morning Refresh): Refresh today's live racecards for scratches,
    track condition, and moisture without re-syncing 45 days of historical results.
    Keeps last valid cached racecards if KRA API is slow or returns empty.
    """
    key = req.service_key.strip() or get_saved_api_key()
    if not key:
        raise HTTPException(status_code=400, detail="Missing KRA API key.")
    client = KRAOpenAPIClient(service_key=key)
    for d_info in get_upcoming_kra_dates(days_ahead=7)[:3]:
        try:
            sched = await client.fetch_day_schedule(rc_date=d_info["rc_date"], meet=None)
            if sched:
                _state["live_races"] = sched
                _state["active_race_mode"] = "live"
                _state["using_cached_races"] = False
                return {
                    "status": "refreshed",
                    "rc_date": d_info["rc_date"],
                    "count": len(sched),
                    "using_cached": False,
                }
        except Exception:
            continue

    # Operational stability: keep last valid cached data instead of blanking the screen
    if _state["live_races"]:
        _state["using_cached_races"] = True
        return {
            "status": "cached_fallback",
            "count": len(_state["live_races"]),
            "using_cached": True,
            "message": "KRA API returned no fresh update; keeping last valid cached racecards.",
        }
    raise HTTPException(status_code=502, detail="Could not refresh KRA racecards and no cache available.")


@app.post("/api/config/key")
async def save_api_key(req: SaveKeyRequest) -> dict[str, Any]:
    key = req.service_key.strip()
    save_config({"kra_api_key": key})
    return {"status": "saved", "has_saved_kra_key": bool(key)}


@app.post("/api/config/auto-sync")
def set_auto_sync(req: AutoSyncConfigRequest) -> dict[str, Any]:
    save_config({"auto_sync_enabled": req.enabled})
    return {"status": "updated", "auto_sync_enabled": req.enabled}


@app.post("/api/kra/test-key")
async def test_kra_key(req: SaveKeyRequest) -> dict[str, Any]:
    key = req.service_key.strip() or get_saved_api_key()
    if not key:
        raise HTTPException(status_code=400, detail="Please enter your data.go.kr Service Key first.")
    client = KRAOpenAPIClient(service_key=key)
    try:
        res = await client.test_key()
        save_config({"kra_api_key": key})
        return res
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/kra/sync-and-retrain")
async def sync_and_retrain(req: KRASyncRequest) -> dict[str, Any]:
    key = req.service_key.strip() or get_saved_api_key()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="Missing KRA API key. Save your data.go.kr Service Key in Step 1 first.",
        )
    if req.service_key.strip():
        save_config({"kra_api_key": key})

    today = today_kst()
    if req.start_date and req.end_date:
        s_date = req.start_date.replace("-", "").strip()
        e_date = req.end_date.replace("-", "").strip()
    else:
        days = min(max(int(req.days_back or 30), 1), 1095)
        s_date = (today - timedelta(days=days)).strftime("%Y%m%d")
        e_date = today.strftime("%Y%m%d")

    try:
        return await _run_sync_and_retrain(
            key,
            s_date,
            e_date,
            req.meets,
            note="manual_sync",
            max_calls=min(max(int(req.max_calls or 220), 20), 260),
            retrain=bool(req.retrain),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"KRA sync failed: {exc}") from exc


@app.post("/api/kra/load-schedule")
async def load_real_schedule(req: KRAScheduleRequest) -> dict[str, Any]:
    key = req.service_key.strip() or get_saved_api_key()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="Missing KRA API key. Save your data.go.kr Service Key first.",
        )
    if req.service_key.strip():
        save_config({"kra_api_key": key})

    client = KRAOpenAPIClient(service_key=key)
    try:
        races = await client.fetch_day_schedule(rc_date=req.rc_date, meet=req.meet)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Failed to load KRA schedule: {exc}") from exc

    if not races:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No KRA racecards published yet for {req.rc_date}. "
                "KRA usually publishes racecards on Wednesday/Thursday before Fri–Sun races."
            ),
        )

    _state["live_races"] = races
    _state["active_race_mode"] = "live"
    return {"status": "loaded", "count": len(races), "races": races}


@app.get("/api/races")
def list_races(meet: int | None = None, mode: str | None = None) -> dict[str, Any]:
    _get_bundle()
    has_key = bool(get_saved_api_key())
    use_mode = mode or _state["active_race_mode"]
    if _state["live_races"] and (use_mode == "live" or has_key):
        races = _state["live_races"]
        actual_mode = "live"
    elif has_key:
        # Real API key is configured: never fall back to fake demo races while syncing
        return {"mode": "syncing" if _state["syncing"] else "live_empty", "races": []}
    else:
        races = _state["demo_races"]
        actual_mode = "demo"

    if meet is not None:
        races = [r for r in races if r["meet"] == meet]
    return {"mode": actual_mode, "races": races}


@app.get("/api/races/{race_id}/predict")
def predict_listed_race(race_id: str) -> dict[str, Any]:
    bundle = _get_bundle()
    for pool in (_state["live_races"], _state["demo_races"]):
        for race in pool:
            if race["race_id"] == race_id:
                res = predict_race(bundle, race)
                save_prediction_log(res)
                return res
    raise HTTPException(status_code=404, detail=f"Race {race_id} not found.")


@app.post("/api/predict")
def predict_custom_race(req: PredictRaceRequest) -> dict[str, Any]:
    bundle = _get_bundle()
    track = TRACKS.get(req.meet, TRACKS[1])
    entries = []
    for r in req.entries:
        d = r.model_dump()
        d.update(
            {
                "race_id": req.race_id,
                "rc_date": req.rc_date,
                "meet": req.meet,
                "track_en": track["name_en"],
                "track_ko": track["name_ko"],
                "rc_no": req.rc_no,
                "rc_dist": req.rc_dist,
                "grade": req.grade,
                "weather": req.weather,
                "track_cond": req.track_cond,
                "moisture_pct": req.moisture_pct,
            }
        )
        entries.append(d)

    race_data = {
        "race_id": req.race_id,
        "rc_date": req.rc_date,
        "meet": req.meet,
        "track_en": track["name_en"],
        "track_ko": track["name_ko"],
        "rc_no": req.rc_no,
        "rc_dist": req.rc_dist,
        "grade": req.grade,
        "weather": req.weather,
        "track_cond": req.track_cond,
        "track_cond_en": TRACK_CONDITION_EN.get(req.track_cond, req.track_cond),
        "moisture_pct": req.moisture_pct,
        "n_runners": len(entries),
        "source": "custom",
        "entries": entries,
    }
    return predict_race(bundle, race_data)


@app.post("/api/kra/fetch")
async def fetch_kra_live_race(req: KRAFetchRequest) -> dict[str, Any]:
    bundle = _get_bundle()
    key = req.service_key.strip() or get_saved_api_key()
    if req.service_key.strip():
        save_config({"kra_api_key": key})
    client = KRAOpenAPIClient(service_key=key or None)
    try:
        race_data = await client.fetch_entry_sheet(
            rc_date=req.rc_date, meet=req.meet, rc_no=req.rc_no
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"KRA API request failed: {exc}") from exc

    return predict_race(bundle, race_data)


@app.post("/api/history/upload-csv")
async def upload_real_history_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """
    Bulk-import real historical KRA race results from CSV (including finish rank `ord`/`순위`)
    into local SQLite and immediately retrain the ML model on real data.
    """
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    col_map = {
        "경주일자": "rc_date",
        "date": "rc_date",
        "경마장": "meet",
        "track": "meet",
        "경주번호": "rc_no",
        "race_no": "rc_no",
        "거리": "rc_dist",
        "distance": "rc_dist",
        "등급": "grade",
        "주로": "track_cond",
        "마번": "chul_no",
        "게이트": "chul_no",
        "gate": "chul_no",
        "마명": "hr_name",
        "horse": "hr_name",
        "기수": "jk_name",
        "jockey": "jk_name",
        "조교사": "tr_name",
        "trainer": "tr_name",
        "레이팅": "rating",
        "부담중량": "wg_budam",
        "마체중": "wg_hr",
        "증감": "wg_diff",
        "연령": "age",
        "성별": "sex",
        "단승배당": "win_odds",
        "배당": "win_odds",
        "odds": "win_odds",
        "순위": "ord",
        "착순": "ord",
        "finish": "ord",
        "rank": "ord",
        "경주기록": "rc_time",
    }
    df = df.rename(
        columns={c: col_map.get(c.strip().lower(), col_map.get(c.strip(), c.strip())) for c in df.columns}
    )
    if "ord" not in df.columns:
        raise HTTPException(
            status_code=400,
            detail="Historical results CSV must include a finish rank column (`ord`, `순위`, `착순`, or `finish`).",
        )

    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        ord_val = row.get("ord")
        if pd.isna(ord_val):
            continue
        try:
            ord_int = int(float(ord_val))
        except (ValueError, TypeError):
            continue
        if ord_int <= 0:
            continue

        meet_raw = str(row.get("meet", "1")).strip()
        if "제주" in meet_raw or meet_raw.lower() == "jeju":
            meet = 2
        elif "부경" in meet_raw or "부산" in meet_raw or "busan" in meet_raw.lower():
            meet = 3
        else:
            try:
                meet = int(float(meet_raw))
            except (ValueError, TypeError):
                meet = 1
        track = TRACKS.get(meet, TRACKS[1])
        rc_date = str(row.get("rc_date", "20261201")).replace("-", "").strip()[:8]
        rc_no = int(float(row.get("rc_no", 1))) if pd.notna(row.get("rc_no", 1)) else 1
        chul_no = int(float(row.get("chul_no", idx + 1))) if pd.notna(row.get("chul_no", idx + 1)) else idx + 1
        race_id = str(row.get("race_id") or f"{rc_date}_{meet}_{rc_no:02d}")
        odds_val = row.get("win_odds")
        odds_f = float(odds_val) if pd.notna(odds_val) and str(odds_val).strip() != "" else None

        rows.append(
            {
                "race_id": race_id,
                "rc_date": rc_date,
                "meet": meet,
                "track_en": track["name_en"],
                "track_ko": track["name_ko"],
                "rc_no": rc_no,
                "rc_dist": int(float(row.get("rc_dist", 1200))) if pd.notna(row.get("rc_dist", 1200)) else 1200,
                "grade": str(row.get("grade", "국5등급")) if pd.notna(row.get("grade", "국5등급")) else "국5등급",
                "track_cond": str(row.get("track_cond", "양호")) if pd.notna(row.get("track_cond", "양호")) else "양호",
                "chul_no": chul_no,
                "hr_no": str(row.get("hr_no") or row.get("hr_name") or f"CSV_{chul_no}"),
                "hr_name": str(row.get("hr_name", f"Horse #{chul_no}")),
                "age": int(float(row.get("age", 4))) if pd.notna(row.get("age", 4)) else 4,
                "sex": str(row.get("sex", "수")) if pd.notna(row.get("sex", "수")) else "수",
                "rating": int(float(row.get("rating", 50))) if pd.notna(row.get("rating", 50)) else 50,
                "wg_budam": float(row.get("wg_budam", 54.0)) if pd.notna(row.get("wg_budam", 54.0)) else 54.0,
                "wg_hr": float(row.get("wg_hr", 480.0)) if pd.notna(row.get("wg_hr", 480.0)) else 480.0,
                "wg_diff": int(float(row.get("wg_diff", 0))) if pd.notna(row.get("wg_diff", 0)) else 0,
                "jk_name": str(row.get("jk_name", "")) if pd.notna(row.get("jk_name", "")) else "",
                "tr_name": str(row.get("tr_name", "")) if pd.notna(row.get("tr_name", "")) else "",
                "win_odds": odds_f,
                "ord": ord_int,
                "rc_time": float(row.get("rc_time", 0.0)) if pd.notna(row.get("rc_time", 0.0)) else None,
            }
        )

    saved = upsert_race_results(rows)
    dates = sorted({r["rc_date"] for r in rows})
    log_sync(dates[0] if dates else "", dates[-1] if dates else "", saved["races_saved"], saved["rows_saved"], note="csv_history_import")

    stats = get_history_stats()
    retrained = False
    if stats["total_races"] >= 3:
        real_df = load_real_history_df()
        bundle = await asyncio.to_thread(train_model, real_df, True, "real")
        _state["bundle"] = bundle
        retrained = True
    else:
        bundle = _get_bundle()

    return {
        "status": "imported",
        "races_saved": saved["races_saved"],
        "rows_saved": saved["rows_saved"],
        "retrained_on_real_data": retrained,
        "history_stats": stats,
        "metrics": bundle.metrics,
        "feature_importances": bundle.feature_importances,
        "training_summary": bundle.training_summary,
    }


@app.post("/api/upload-csv")
async def upload_csv_racecard(
    file: UploadFile = File(...),
    meet: int = Form(1),
    rc_dist: int = Form(1200),
    track_cond: str = Form("양호"),
    grade: str = Form("국5등급"),
    rc_no: int = Form(1),
    rc_date: str = Form("20261226"),
) -> dict[str, Any]:
    bundle = _get_bundle()
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    col_map = {
        "마번": "chul_no",
        "게이트": "chul_no",
        "gate": "chul_no",
        "마명": "hr_name",
        "horse": "hr_name",
        "기수": "jk_name",
        "jockey": "jk_name",
        "조교사": "tr_name",
        "trainer": "tr_name",
        "레이팅": "rating",
        "부담중량": "wg_budam",
        "weight": "wg_budam",
        "마체중": "wg_hr",
        "증감": "wg_diff",
        "연령": "age",
        "성별": "sex",
        "단승배당": "win_odds",
        "배당": "win_odds",
        "odds": "win_odds",
    }
    df = df.rename(
        columns={c: col_map.get(c.strip().lower(), col_map.get(c.strip(), c.strip())) for c in df.columns}
    )

    track = TRACKS.get(meet, TRACKS[1])
    entries: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        odds_val = row.get("win_odds")
        odds_float = float(odds_val) if pd.notna(odds_val) and str(odds_val).strip() != "" else None
        entries.append(
            {
                "race_id": f"{rc_date}_{meet}_{rc_no:02d}_csv",
                "rc_date": rc_date,
                "meet": meet,
                "track_en": track["name_en"],
                "track_ko": track["name_ko"],
                "rc_no": rc_no,
                "rc_dist": int(row.get("rc_dist", rc_dist)) if pd.notna(row.get("rc_dist", rc_dist)) else rc_dist,
                "grade": str(row.get("grade", grade)) if pd.notna(row.get("grade", grade)) else grade,
                "track_cond": str(row.get("track_cond", track_cond)) if pd.notna(row.get("track_cond", track_cond)) else track_cond,
                "chul_no": int(row.get("chul_no", idx + 1)) if pd.notna(row.get("chul_no", idx + 1)) else idx + 1,
                "hr_no": str(row.get("hr_no", f"CSV_{idx + 1}")),
                "hr_name": str(row.get("hr_name", f"Horse #{idx + 1}")),
                "age": int(row.get("age", 4)) if pd.notna(row.get("age", 4)) else 4,
                "sex": str(row.get("sex", "수")) if pd.notna(row.get("sex", "수")) else "수",
                "rating": int(row.get("rating", 50)) if pd.notna(row.get("rating", 50)) else 50,
                "wg_budam": float(row.get("wg_budam", 54.0)) if pd.notna(row.get("wg_budam", 54.0)) else 54.0,
                "wg_hr": float(row.get("wg_hr", 480.0)) if pd.notna(row.get("wg_hr", 480.0)) else 480.0,
                "wg_diff": int(row.get("wg_diff", 0)) if pd.notna(row.get("wg_diff", 0)) else 0,
                "jk_name": str(row.get("jk_name", "")) if pd.notna(row.get("jk_name", "")) else "",
                "tr_name": str(row.get("tr_name", "")) if pd.notna(row.get("tr_name", "")) else "",
                "win_odds": odds_float,
            }
        )

    race_data = {
        "race_id": f"{rc_date}_{meet}_{rc_no:02d}_csv",
        "rc_date": rc_date,
        "meet": meet,
        "track_en": track["name_en"],
        "track_ko": track["name_ko"],
        "rc_no": rc_no,
        "rc_dist": rc_dist,
        "grade": grade,
        "track_cond": track_cond,
        "track_cond_en": TRACK_CONDITION_EN.get(track_cond, track_cond),
        "n_runners": len(entries),
        "source": "csv_upload",
        "entries": entries,
    }
    return predict_race(bundle, race_data)


@app.get("/api/template.csv", response_class=PlainTextResponse)
def download_csv_template() -> str:
    return (
        "chul_no,hr_name,age,sex,rating,wg_budam,wg_hr,wg_diff,jk_name,tr_name,win_odds\n"
        "1,청담도끼,4,수,72,55.5,492,2,문세영,박대흥,3.4\n"
        "2,라온스타,3,암,65,53.0,468,-4,김용근,송문길,5.8\n"
        "3,위너챔프,5,거,70,56.0,505,0,유승완,서인석,4.2\n"
        "4,골든윈드,4,수,61,54.0,478,6,박태종,김동균,11.5\n"
        "5,스피드킹,3,수,68,54.5,485,-2,이혁,안병기,6.1\n"
        "6,블랙스톰,4,암,58,52.5,462,8,송재철,이관호,16.4\n"
    )


@app.post("/api/retrain")
def retrain_endpoint() -> dict[str, Any]:
    bundle = train_model(save=True)
    _state["bundle"] = bundle
    return {
        "status": "retrained",
        "metrics": bundle.metrics,
        "feature_importances": bundle.feature_importances,
        "training_summary": bundle.training_summary,
        "history_stats": get_history_stats(),
    }
