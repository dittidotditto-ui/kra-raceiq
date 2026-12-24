"""End-to-end smoke test for KRA RaceIQ (including real-data sync & continuous retrain)."""

import io
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx
from fastapi.testclient import TestClient

from src import storage
from src.app import app
from src.kra_api import _parse_kra_response


def main() -> None:
    # Isolate DB & config in a temporary directory during tests
    with tempfile.TemporaryDirectory() as tmpdir:
        storage.DATA_DIR = Path(tmpdir)
        storage.DB_PATH = storage.DATA_DIR / "kra_history.db"
        storage.CONFIG_PATH = storage.DATA_DIR / "config.json"

        # 1. Verify KRA XML auth error parser
        xml_err = httpx.Response(
            200,
            text="<OpenAPI_ServiceResponse><cmmMsgHeader><returnAuthMsg>SERVICE_KEY_IS_NOT_REGISTERED_ERROR</returnAuthMsg><returnReasonCode>30</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>",
        )
        try:
            _parse_kra_response(xml_err)
            raise AssertionError("Should have raised RuntimeError for XML key error")
        except RuntimeError as exc:
            assert "10–30 min" in str(exc), f"Unexpected error msg: {exc}"
            print("XML ERROR PARSER OK")

        with TestClient(app) as client:
            # 2. Dashboard & initial status
            r_home = client.get("/")
            assert r_home.status_code == 200
            assert "Real KRA Data &amp; Sync" in r_home.text

            status = client.get("/api/status").json()
            assert len(status["upcoming_kra_dates"]) >= 1
            print("INITIAL STATUS OK | Upcoming KRA dates:", [d["rc_date"] for d in status["upcoming_kra_dates"][:3]])

            # 3. Save API key & auto-sync toggle
            r_key = client.post("/api/config/key", json={"service_key": "DUMMY_TEST_KEY"})
            assert r_key.status_code == 200 and r_key.json()["has_saved_kra_key"] is True
            r_auto = client.post("/api/config/auto-sync", json={"enabled": True})
            assert r_auto.status_code == 200 and r_auto.json()["auto_sync_enabled"] is True
            print("CONFIG & AUTO-SYNC TOGGLE OK")

            # 4. Simulate today's finished races imported via historical CSV -> retrains on REAL data
            csv_lines = [
                "rc_date,meet,rc_no,rc_dist,grade,track_cond,chul_no,hr_name,age,sex,rating,wg_budam,wg_hr,wg_diff,jk_name,tr_name,win_odds,ord,rc_time"
            ]
            # 6 finished races across 2 race days (today & last week)
            for day_idx, d_str in enumerate(["20261219", "20261225"]):
                for rc_no in (1, 2, 3):
                    for gate in range(1, 7):
                        csv_lines.append(
                            f"{d_str},1,{rc_no},1200,국5등급,양호,{gate},실전말{gate},4,수,{75 - gate*3},{55.0 - gate*0.5},485,0,문세영,박대흥,{2.2 + gate*1.8:.1f},{gate},{73.0 + gate*0.3:.2f}"
                        )
            csv_bytes = "\n".join(csv_lines).encode("utf-8")
            r_hist = client.post(
                "/api/history/upload-csv",
                files={"file": ("real_results.csv", csv_bytes, "text/csv")},
            )
            assert r_hist.status_code == 200, r_hist.text
            hist_res = r_hist.json()
            assert hist_res["retrained_on_real_data"] is True
            assert hist_res["training_summary"]["data_source"] == "real"
            assert hist_res["history_stats"]["total_races"] == 6
            print("CONTINUOUS REAL RETRAIN OK | Races in SQLite:", hist_res["history_stats"]["total_races"])

            # 5. Now predict NEXT WEEK's race using the freshly updated real-data model
            next_week_payload = {
                "race_id": "20270102_1_01",
                "rc_date": "20270102",
                "meet": 1,
                "rc_no": 1,
                "rc_dist": 1200,
                "grade": "국5등급",
                "track_cond": "양호",
                "entries": [
                    {"chul_no": 1, "hr_no": "실전말1", "hr_name": "실전말1", "age": 4, "sex": "수", "rating": 72, "wg_budam": 54.5, "wg_hr": 486, "wg_diff": 1, "jk_name": "문세영", "tr_name": "박대흥", "win_odds": 2.4},
                    {"chul_no": 2, "hr_no": "실전말2", "hr_name": "실전말2", "age": 4, "sex": "수", "rating": 69, "wg_budam": 54.0, "wg_hr": 485, "wg_diff": 0, "jk_name": "김용근", "tr_name": "송문길", "win_odds": 4.1},
                    {"chul_no": 3, "hr_no": "실전말5", "hr_name": "실전말5", "age": 4, "sex": "수", "rating": 60, "wg_budam": 52.5, "wg_hr": 480, "wg_diff": -5, "jk_name": "유승완", "tr_name": "서인석", "win_odds": 11.0},
                ],
            }
            r_next = client.post("/api/predict", json=next_week_payload)
            assert r_next.status_code == 200, r_next.text
            top_next = r_next.json()["top_pick"]
            assert top_next["hr_name"] == "실전말1", f"Expected 실전말1 on top after winning today, got {top_next}"
            print(f"NEXT WEEK PREDICTION OK: #{top_next['chul_no']} {top_next['hr_name']} ({top_next['win_pct']}% Win)")

            print("ALL END-TO-END TESTS PASSED!")


if __name__ == "__main__":
    main()
