"""
Local SQLite persistence for real KRA historical race results and local API config.

Allows KRA RaceIQ to:
- Store real historical KRA race results incrementally without duplicates
- Automatically ingest newly finished races (e.g. today's races) and retrain
  so next week's predictions reflect the latest form
- Persist the user's data.go.kr API key locally in data/config.json
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "kra_history.db"
CONFIG_PATH = DATA_DIR / "config.json"

RESULT_COLUMNS = [
    "race_id",
    "rc_date",
    "meet",
    "track_en",
    "track_ko",
    "rc_no",
    "rc_dist",
    "grade",
    "weather",
    "track_cond",
    "moisture_pct",
    "chul_no",
    "hr_no",
    "hr_name",
    "sire_name",
    "running_style",
    "ord1c",
    "ord2c",
    "ord3c",
    "ord4c",
    "s1f",
    "g3f",
    "g1f",
    "training_score",
    "age",
    "sex",
    "rating",
    "wg_budam",
    "wg_hr",
    "wg_diff",
    "jk_name",
    "tr_name",
    "rc_cnt_t",
    "ord1_cnt_t",
    "ord2_cnt_t",
    "ord3_cnt_t",
    "rc_cnt_y",
    "ord1_cnt_y",
    "win_odds",
    "ord",
    "rc_time",
]


def _get_conn() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with closing(_get_conn()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS race_results (
                race_id TEXT NOT NULL,
                rc_date TEXT NOT NULL,
                meet INTEGER NOT NULL,
                track_en TEXT,
                track_ko TEXT,
                rc_no INTEGER NOT NULL,
                rc_dist INTEGER,
                grade TEXT,
                weather TEXT,
                track_cond TEXT,
                moisture_pct INTEGER,
                chul_no INTEGER NOT NULL,
                hr_no TEXT,
                hr_name TEXT,
                sire_name TEXT,
                running_style TEXT,
                ord1c INTEGER,
                ord2c INTEGER,
                ord3c INTEGER,
                ord4c INTEGER,
                s1f REAL,
                g3f REAL,
                g1f REAL,
                training_score REAL,
                age INTEGER,
                sex TEXT,
                rating INTEGER,
                wg_budam REAL,
                wg_hr REAL,
                wg_diff INTEGER,
                jk_name TEXT,
                tr_name TEXT,
                rc_cnt_t INTEGER,
                ord1_cnt_t INTEGER,
                ord2_cnt_t INTEGER,
                ord3_cnt_t INTEGER,
                rc_cnt_y INTEGER,
                ord1_cnt_y INTEGER,
                win_odds REAL,
                ord INTEGER NOT NULL,
                rc_time REAL,
                synced_at TEXT DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (race_id, chul_no)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_race_results_date_meet ON race_results(rc_date, meet)"
        )
        # Safe schema migration for existing DBs
        existing_cols = {
            r["name"] for r in conn.execute("PRAGMA table_info(race_results)").fetchall()
        }
        migrations = {
            "weather": "TEXT",
            "moisture_pct": "INTEGER",
            "sire_name": "TEXT",
            "running_style": "TEXT",
            "ord1c": "INTEGER",
            "ord2c": "INTEGER",
            "ord3c": "INTEGER",
            "ord4c": "INTEGER",
            "s1f": "REAL",
            "g3f": "REAL",
            "g1f": "REAL",
            "training_score": "REAL",
            "rc_cnt_t": "INTEGER",
            "ord1_cnt_t": "INTEGER",
            "ord2_cnt_t": "INTEGER",
            "ord3_cnt_t": "INTEGER",
            "rc_cnt_y": "INTEGER",
            "ord1_cnt_y": "INTEGER",
        }
        for col, col_type in migrations.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE race_results ADD COLUMN {col} {col_type}")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                synced_at TEXT NOT NULL,
                start_date TEXT,
                end_date TEXT,
                races_added INTEGER DEFAULT 0,
                rows_upserted INTEGER DEFAULT 0,
                note TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prediction_logs (
                race_id TEXT PRIMARY KEY,
                rc_date TEXT NOT NULL,
                meet INTEGER NOT NULL,
                track_ko TEXT,
                rc_no INTEGER NOT NULL,
                pick1_no INTEGER,
                pick1_name TEXT,
                pick1_win_pct REAL,
                top3_nos TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
        # One-time integrity check: if old rows had `plc` (place odds) saved as `ord` (multiple ord=1 winners per race),
        # purge those corrupted rows so clean stOrd/rcTime + real win odds rows sync freshly.
        bad_races = conn.execute(
            "SELECT COUNT(*) AS cnt FROM (SELECT race_id FROM race_results WHERE ord = 1 GROUP BY race_id HAVING COUNT(*) >= 2)"
        ).fetchone()["cnt"]
        if bad_races and int(bad_races) >= 3:
            conn.execute("DELETE FROM race_results")
            conn.execute("DELETE FROM prediction_logs")
            conn.commit()


def upsert_race_results(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Insert or update real KRA race result rows. Returns counts of races/rows saved."""
    init_db()
    if not rows:
        return {"races_saved": 0, "rows_saved": 0}

    valid_rows = [r for r in rows if r.get("ord") is not None and int(r["ord"]) > 0]
    if not valid_rows:
        return {"races_saved": 0, "rows_saved": 0}

    placeholders = ", ".join(["?"] * len(RESULT_COLUMNS))
    cols_sql = ", ".join(RESULT_COLUMNS)
    update_cols = ", ".join(
        f"{c}=excluded.{c}" for c in RESULT_COLUMNS if c not in ("race_id", "chul_no")
    )

    sql = f"""
        INSERT INTO race_results ({cols_sql})
        VALUES ({placeholders})
        ON CONFLICT(race_id, chul_no) DO UPDATE SET
            {update_cols},
            synced_at = CURRENT_TIMESTAMP
    """

    values = [tuple(r.get(c) for c in RESULT_COLUMNS) for r in valid_rows]
    unique_races = {r["race_id"] for r in valid_rows}

    with closing(_get_conn()) as conn:
        conn.executemany(sql, values)
        conn.commit()

    return {"races_saved": len(unique_races), "rows_saved": len(valid_rows)}


def log_sync(start_date: str, end_date: str, races_added: int, rows_upserted: int, note: str = "") -> None:
    init_db()
    with closing(_get_conn()) as conn:
        conn.execute(
            """
            INSERT INTO sync_log (synced_at, start_date, end_date, races_added, rows_upserted, note)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (datetime.now().isoformat(timespec="seconds"), start_date, end_date, races_added, rows_upserted, note),
        )
        conn.commit()


def load_real_history_df() -> pd.DataFrame:
    init_db()
    with closing(_get_conn()) as conn:
        df = pd.read_sql_query(
            f"SELECT {', '.join(RESULT_COLUMNS)} FROM race_results ORDER BY rc_date, meet, rc_no, chul_no",
            conn,
        )
    return df


def get_synced_date_meets() -> set[tuple[str, int]]:
    """Return set of (rc_date, meet) pairs already stored in DB so incremental sync skips them."""
    init_db()
    with closing(_get_conn()) as conn:
        rows = conn.execute("SELECT DISTINCT rc_date, meet FROM race_results").fetchall()
    return {(str(r["rc_date"]), int(r["meet"])) for r in rows}


def get_history_stats() -> dict[str, Any]:
    init_db()
    with closing(_get_conn()) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(DISTINCT race_id) AS total_races,
                COUNT(*) AS total_entries,
                MIN(rc_date) AS min_date,
                MAX(rc_date) AS max_date
            FROM race_results
            """
        ).fetchone()
        meets = [
            r["meet"]
            for r in conn.execute("SELECT DISTINCT meet FROM race_results ORDER BY meet").fetchall()
        ]
        last_sync = conn.execute(
            "SELECT synced_at, start_date, end_date, races_added, note FROM sync_log ORDER BY id DESC LIMIT 1"
        ).fetchone()

    return {
        "total_races": int(row["total_races"] or 0),
        "total_entries": int(row["total_entries"] or 0),
        "min_date": row["min_date"],
        "max_date": row["max_date"],
        "meets": meets,
        "last_sync": dict(last_sync) if last_sync else None,
    }


def load_config() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_PATH.exists():
        try:
            return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    cfg = load_config()
    cfg.update(updates)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return cfg


def get_saved_api_key() -> str:
    env_key = os.getenv("KRA_API_KEY", "").strip()
    if env_key:
        return env_key
    return str(load_config().get("kra_api_key", "")).strip()


def save_prediction_log(pred_payload: dict[str, Any]) -> None:
    """Persist a live race prediction snapshot so it can be graded once actual results arrive."""
    race = pred_payload.get("race", {})
    if race.get("source") == "demo":
        return
    preds = pred_payload.get("predictions", [])
    if not preds:
        return
    init_db()
    top1 = preds[0]
    top3_nos = ",".join(str(p["chul_no"]) for p in preds[:3])
    with closing(_get_conn()) as conn:
        conn.execute(
            """
            INSERT INTO prediction_logs (
                race_id, rc_date, meet, track_ko, rc_no,
                pick1_no, pick1_name, pick1_win_pct, top3_nos, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(race_id) DO UPDATE SET
                pick1_no=excluded.pick1_no,
                pick1_name=excluded.pick1_name,
                pick1_win_pct=excluded.pick1_win_pct,
                top3_nos=excluded.top3_nos,
                created_at=excluded.created_at
            """,
            (
                str(race.get("race_id", "")),
                str(race.get("rc_date", "")),
                int(race.get("meet", 1)),
                str(race.get("track_ko", "")),
                int(race.get("rc_no", 1)),
                int(top1["chul_no"]),
                str(top1["hr_name"]),
                float(top1["win_pct"]),
                top3_nos,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()


def get_graded_predictions(limit: int = 30) -> dict[str, Any]:
    """Compare logged live predictions against actual finished KRA race results in SQLite."""
    init_db()
    with closing(_get_conn()) as conn:
        logs = conn.execute(
            "SELECT * FROM prediction_logs ORDER BY rc_date DESC, meet ASC, rc_no DESC LIMIT ?",
            (limit,),
        ).fetchall()

        graded_rows: list[dict[str, Any]] = []
        n_graded = 0
        n_win_hits = 0
        n_place_hits = 0
        staked = 0.0
        returned = 0.0

        for log in logs:
            race_id = log["race_id"]
            res_rows = conn.execute(
                "SELECT chul_no, hr_name, ord, win_odds FROM race_results WHERE race_id = ? ORDER BY ord ASC",
                (race_id,),
            ).fetchall()
            if not res_rows:
                graded_rows.append(
                    {
                        "race_id": race_id,
                        "rc_date": log["rc_date"],
                        "track_ko": log["track_ko"],
                        "rc_no": log["rc_no"],
                        "pick1": f"#{log['pick1_no']} {log['pick1_name']} ({log['pick1_win_pct']}%)",
                        "actual_winner": None,
                        "pick1_ord": None,
                        "status": "pending",
                    }
                )
                continue

            winner = res_rows[0]
            pick1_name = str(log["pick1_name"] or "").strip()
            pick1_row = next(
                (r for r in res_rows if pick1_name and str(r["hr_name"] or "").strip() == pick1_name),
                None,
            ) or next((r for r in res_rows if int(r["chul_no"]) == int(log["pick1_no"])), None)
            pick1_ord = int(pick1_row["ord"]) if pick1_row else None
            n_graded += 1
            hit_win = pick1_ord == 1 and str(winner["hr_name"] or "").strip() == str(pick1_row["hr_name"] or "").strip() if pick1_row else False
            hit_place = pick1_ord is not None and pick1_ord <= 3
            if hit_win:
                n_win_hits += 1
            if hit_place:
                n_place_hits += 1
            if pick1_row and pick1_row["win_odds"] and float(pick1_row["win_odds"]) > 1.0:
                staked += 1.0
                if hit_win:
                    returned += float(pick1_row["win_odds"])

            graded_rows.append(
                {
                    "race_id": race_id,
                    "rc_date": log["rc_date"],
                    "track_ko": log["track_ko"],
                    "rc_no": log["rc_no"],
                    "pick1": f"#{log['pick1_no']} {log['pick1_name']} ({log['pick1_win_pct']}%)",
                    "actual_winner": f"#{winner['chul_no']} {winner['hr_name']}",
                    "pick1_ord": pick1_ord,
                    "status": "win" if hit_win else ("place" if hit_place else "miss"),
                }
            )

    return {
        "graded_count": n_graded,
        "win_hit_pct": round(n_win_hits / max(n_graded, 1) * 100, 1) if n_graded else None,
        "place_hit_pct": round(n_place_hits / max(n_graded, 1) * 100, 1) if n_graded else None,
        "roi_pct": round((returned - staked) / staked * 100, 1) if staked > 0 else None,
        "rows": graded_rows,
    }
