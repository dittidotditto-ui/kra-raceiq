"""
Leak-free feature engineering for Korean horse racing (KRA) covering all 16 handicapping factors:

1. 말혈통 (Pedigree/Bloodline): Sire career win/top-3 & distance-category progeny rate
2. 기수 (Jockey): Jockey win/top-3 & jockey-trainer combo synergy
3. 훈련상태 (Training/Fitness): Training score & relative fitness vs field
4-6. 선행/선입/추입 (Running Style & Pace Scenario): Front-runner, Stalker, Closer + pace pressure
7. 날씨 (Weather): Sunny, Cloudy, Rain, Snow
8. 주로상태 (Track Condition): 건조/양호/다습/포화/불량 + horse track-condition affinity
9. 함수율 (Moisture Content %): Exact track moisture % + wet-sand speed interaction
10. 출발 게이트이점 (Gate Bias): Track- & distance-weighted inside gate bias
11-13. 단거리/중거리/장거리 (Sprint/Middle/Long): Distance category + horse & sire affinity
14. 휴양마 (Layoff Horse): Days since last race & 60+ day layoff flag
15. 배당 (Odds): Market implied probability & odds rank
16. 서울/부산/제주/영천 주로 특성 (Track Characteristics): Homestretch length, pace bias, gate bias
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .demo_data import MOISTURE_RANGE_BY_COND, TRACKS, get_distance_category

FEATURE_COLUMNS: list[str] = [
    # Track & race characteristics (서울/부산/제주/영천 주로 특성)
    "meet",
    "track_stretch_m",
    "track_inside_bias",
    "rc_dist",
    "is_sprint",
    "is_middle",
    "is_long",
    "weather_code",
    "is_rain_snow",
    "track_cond_code",
    "moisture_pct",
    "n_runners",
    # Gate / Post position bias (출발 게이트이점)
    "chul_no",
    "gate_rel",
    "track_gate_bias_score",
    # Horse physical & rating (race-relative z-score + rank)
    "age",
    "sex_code",
    "rating",
    "rating_rel",
    "rating_z",
    "rating_diff_to_top",
    "rating_rank",
    "wg_budam",
    "wg_budam_rel",
    "wg_hr",
    "wg_diff",
    "abs_wg_diff",
    # Running style & Pace scenario (선행/선입/추입 전개)
    # NOTE: Heuristic Fitness (/100) is kept for UI display only (excluded from ML to prevent double-counting raw features)
    "is_front_runner",
    "is_stalker",
    "is_closer",
    "pace_front_advantage",
    "pace_closer_advantage",
    "moisture_front_interaction",
    "track_pace_fit",
    # Horse historical form, sectionals (race-relative), & Layoff (휴양마)
    "hr_starts",
    "hr_win_rate",
    "hr_win_rate_rel",
    "hr_top3_rate",
    "hr_1yr_win_rate",
    "hr_winless_long",
    "hr_avg_ord",
    "hr_ema_ord",
    "hr_recent3_avg_ord",
    "hr_recent3_top3_rate",
    "hr_dist_cat_top3_rate",
    "hr_cond_top3_rate",
    "s1f_rel",
    "g3f_rel",
    "g1f_rel",
    "corner_move_3c_4c",
    "early_position_avg",
    "c4_pos_pct",
    "stretch_stamina_gain",
    "hr_avg_speed_mps",
    "hr_speed_rel",
    "days_since_last_race",
    "is_layoff_horse",
    # Bloodline / Pedigree (말혈통)
    "sire_win_rate",
    "sire_top3_rate",
    "sire_dist_top3_rate",
    # Jockey, Trainer & Jockey-Change signal (기수 교체 / 업그레이드 / 최근 30일 폼 / 기수×주로 / 기수×마필)
    "jk_starts",
    "jk_win_rate",
    "jk_win_rate_rel",
    "jk_top3_rate",
    "jk_recent30_win_rate",
    "jk_track_win_rate",
    "hr_jk_top3_rate",
    "jk_changed",
    "jk_upgrade_delta",
    "tr_starts",
    "tr_win_rate",
    "tr_recent30_win_rate",
    "tr_top3_rate",
    "jk_tr_top3_rate",
    # Market Odds (배당)
    "implied_prob",
    "implied_prob_norm",
    "odds_rank",
]

ODDS_FEATURES: set[str] = {"implied_prob", "implied_prob_norm", "odds_rank"}
FUNDAMENTAL_FEATURE_COLUMNS: list[str] = [c for c in FEATURE_COLUMNS if c not in ODDS_FEATURES]

FEATURE_LABELS: dict[str, str] = {
    "implied_prob_norm": "Market Implied Win % (단승 배당)",
    "implied_prob": "Raw Market Probability (배당)",
    "odds_rank": "Odds Favorite Rank (배당 순위)",
    "rating_rel": "Rating vs Field (레이팅 편차)",
    "rating_z": "Rating Z-Score in Race (레이팅 Z점수)",
    "rating_diff_to_top": "Rating Gap to Top Horse (최고 레이팅 격차)",
    "rating": "KRA Official Rating (레이팅)",
    "rating_rank": "Rating Rank in Race",
    "hr_recent3_avg_ord": "Recent 3-Race Form (최근 3전 순위)",
    "hr_ema_ord": "Recency-Weighted EMA Form (지수이동평균 폼)",
    "hr_recent3_top3_rate": "Recent 3-Race Top-3 %",
    "hr_avg_ord": "Career Avg Finish",
    "hr_win_rate": "Horse Career Win % (통산 승률)",
    "hr_win_rate_rel": "Horse Win % vs Field (승률 편차)",
    "hr_top3_rate": "Horse Career Top-3 % (통산 연승률)",
    "hr_1yr_win_rate": "Horse 1-Year Win % (최근 1년 승률)",
    "hr_winless_long": "Long Winless Streak Flag (장기 무승마)",
    "hr_dist_cat_top3_rate": "Sprint/Mid/Long Affinity (거리 적성)",
    "hr_cond_top3_rate": "Track Condition Affinity (주로 적성)",
    "s1f_rel": "S1F vs Field Delta (초반 S1F 편차)",
    "g3f_rel": "G3F vs Field Delta (종반 G3F 편차)",
    "g1f_rel": "G1F vs Field Delta (막판 G1F 편차)",
    "corner_move_3c_4c": "3C→4C Corner Gain (3C→4C 추입 탄력)",
    "early_position_avg": "Early Position 1C–2C Avg (초반 선행력)",
    "c4_pos_pct": "4C Relative Position % (4코너 위치 비율)",
    "stretch_stamina_gain": "4C→Finish Stretch Stamina (직선주로 지구력)",
    "hr_avg_speed_mps": "Avg Race Speed m/s (평균 초속)",
    "hr_speed_rel": "Speed Rating vs Field (기록 편차)",
    "jk_win_rate_rel": "Jockey Win % vs Field (기수 승률 편차)",
    "jk_recent30_win_rate": "Jockey 30-Day Hot Streak (기수 최근 30일 승률)",
    "jk_track_win_rate": "Jockey × Track Win % (기수×경기장 승률)",
    "hr_jk_top3_rate": "Horse–Jockey Pair Top-3 % (마필×기수 호흡)",
    "jk_changed": "Jockey Change Flag (기수 교체)",
    "jk_upgrade_delta": "Jockey Upgrade Delta (기수 승률 상승폭)",
    "tr_recent30_win_rate": "Trainer 30-Day Form (조교사 최근 30일 승률)",
    "sire_win_rate": "Pedigree / Sire Win % (말혈통 승률)",
    "sire_top3_rate": "Pedigree / Sire Top-3 % (말혈통 연승률)",
    "sire_dist_top3_rate": "Pedigree Distance Aptitude (혈통 거리적성)",
    "training_score": "Training Fitness Score (훈련상태)",
    "training_score_rel": "Training Fitness vs Field (훈련상태 편차)",
    "pace_front_advantage": "Front-Runner Pace Edge (선행 전개 이점)",
    "pace_closer_advantage": "Closer Pace Edge (추입 전개 이점)",
    "moisture_front_interaction": "Moisture % x Front Speed (함수율×선행)",
    "track_pace_fit": "Track Characteristics x Pace (주로특성×전개)",
    "moisture_pct": "Track Moisture % (함수율)",
    "weather_code": "Weather Condition (날씨)",
    "is_layoff_horse": "Layoff Horse Flag ≥60d (휴양마)",
    "days_since_last_race": "Days Since Last Start (출주 간격)",
    "track_gate_bias_score": "Post Position Gate Bias (출발 게이트이점)",
    "track_stretch_m": "Track Homestretch Length (경기장 직선주로)",
    "jk_win_rate": "Jockey Win % (기수 승률)",
    "jk_top3_rate": "Jockey Top-3 % (기수 연승률)",
    "tr_win_rate": "Trainer Win % (조교사 승률)",
    "tr_top3_rate": "Trainer Top-3 % (조교사 연승률)",
    "jk_tr_top3_rate": "Jockey-Trainer Combo %",
    "wg_budam_rel": "Carried Weight vs Field (부담중량 편차)",
    "wg_budam": "Carried Weight (부담중량)",
    "abs_wg_diff": "Horse Weight Fluctuation (마체중 변동폭)",
}

SEX_MAP = {"수": 0, "암": 1, "거": 2}
COND_MAP = {"건조": 0, "양호": 1, "다습": 2, "포화": 3, "불량": 4}
WEATHER_MAP = {"맑음": 0, "흐림": 1, "비": 2, "눈": 3}


def _parse_date(rc_date: str) -> datetime:
    s = str(rc_date).replace("-", "").strip()
    try:
        return datetime.strptime(s[:8], "%Y%m%d")
    except ValueError:
        return datetime(2026, 1, 1)


def _smoothed_rate(successes: float, trials: float, prior_rate: float, prior_strength: float = 5.0) -> float:
    return (successes + prior_rate * prior_strength) / (trials + prior_strength)


class HistoricalStatsTracker:
    """Tracks cumulative entity stats chronologically without future leakage."""

    def __init__(self) -> None:
        # horse_key -> list of (dt, ord, dist_cat_ko, cond, ord1c_rel)
        self.horse: dict[str, list[tuple[datetime, int, str, str, float]]] = defaultdict(list)
        # horse_key -> list of sectional dicts: {rc_dist, rc_time, speed_mps, s1f, g3f, g1f, ord2c, ord3c, ord4c}
        self.horse_sectionals: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.horse_sire: dict[str, str] = {}
        self.horse_last_weight: dict[str, float] = {}
        self.horse_jockey_hist: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
        # sire_name -> list of (rc_dt, ord, dist_cat_ko)
        self.sire: dict[str, list[tuple[datetime, int, str]]] = defaultdict(list)
        # jockey_name -> list of (rc_dt, ord, meet)
        self.jockey: dict[str, list[tuple[datetime, int, int]]] = defaultdict(list)
        # trainer_name -> list of (rc_dt, ord)
        self.trainer: dict[str, list[tuple[datetime, int]]] = defaultdict(list)
        self.combo: dict[tuple[str, str], list[tuple[datetime, int]]] = defaultdict(list)
        self.hr_jk: dict[tuple[str, str], list[tuple[datetime, int]]] = defaultdict(list)

    def _horse_key(self, row: dict[str, Any]) -> str:
        name = str(row.get("hr_name") or "").strip()
        if name:
            return name
        return str(row.get("hr_no") or "").strip()

    def infer_running_style(self, row: dict[str, Any], is_training: bool = False) -> str:
        # During training/validation, NEVER peek at the current race's own 1C-4C corners (target leakage!).
        # Only use explicit 1C-4C inputs during live prediction / What-If simulation.
        if not is_training:
            c_early = next(
                (
                    int(row.get(k))
                    for k in ("ord1c", "ord2c", "ord3c", "ord4c")
                    if row.get(k) is not None and not pd.isna(row.get(k)) and int(row.get(k)) > 0
                ),
                0,
            )
            if c_early > 0:
                if c_early <= 3:
                    return "선행"
                if c_early <= 6:
                    return "선입"
                return "추입"
            explicit = str(row.get("running_style") or "").strip()
            if explicit in ("선행", "선입", "추입"):
                return explicit
        hr_key = self._horse_key(row)
        rc_dt = _parse_date(str(row.get("rc_date", "20991231")))
        # Strict point-in-time guard: ONLY look at races strictly BEFORE rc_dt (zero same-day/future leakage!)
        h_hist = [r for r in self.horse.get(hr_key, []) if r[0] < rc_dt]
        if h_hist:
            valid_early = [r[4] for r in h_hist[-5:] if r[4] > 0]
            if valid_early:
                avg_early = float(np.mean(valid_early))
                if avg_early <= 0.36:
                    return "선행"
                if avg_early <= 0.66:
                    return "선입"
                return "추입"
            # Fallback from career finish pattern if corner positions were absent
            avg_ord = float(np.mean([r[1] for r in h_hist[-5:]]))
            if avg_ord <= 3.2:
                return "선행"
            if avg_ord <= 6.2:
                return "선입"
            return "추입"
        return "신마"

    def get_sectional_summary(self, row: dict[str, Any]) -> dict[str, Any]:
        """Return recent average S1F, G3F, G1F, 2C-3C-4C corners, and best/last final time."""
        hr_key = self._horse_key(row)
        rc_dt = _parse_date(str(row.get("rc_date", "20991231")))
        rc_dist = int(row.get("rc_dist") or 1200)
        secs = [s for s in self.horse_sectionals.get(hr_key, []) if (s.get("rc_dt") is None or s["rc_dt"] < rc_dt)]
        h_hist = [r for r in self.horse.get(hr_key, []) if r[0] < rc_dt]
        recent_finishes = "-".join(str(r[1]) for r in h_hist[-5:]) if h_hist else None
        if not secs:
            return {
                "avg_s1f": None,
                "avg_g3f": None,
                "avg_g1f": None,
                "avg_speed_mps": None,
                "last_corners": None,
                "last_final_time": None,
                "best_dist_time": None,
                "recent_finishes": recent_finishes,
            }
        recent = secs[-5:]
        s1fs = [s["s1f"] for s in recent if s.get("s1f")]
        g3fs = [s["g3f"] for s in recent if s.get("g3f")]
        g1fs = [s["g1f"] for s in recent if s.get("g1f")]
        speeds = [s["speed_mps"] for s in recent if s.get("speed_mps")]

        # Last race corners (1C-2C-3C-4C) & derived corner running features
        last_c = None
        c1_vals, c2_vals, c3_vals, c4_vals, move_3c_4c_vals, stretch_gains = [], [], [], [], [], []
        for s in recent:
            c1, c2, c3, c4 = s.get("ord1c"), s.get("ord2c"), s.get("ord3c"), s.get("ord4c")
            # Forward/backfill missing 1C-2C on sprints (1000m-1200m) with closest valid corner
            c1_f = c1 or c2 or c3 or c4
            c2_f = c2 or c1 or c3 or c4
            c3_f = c3 or c4 or c2_f
            c4_f = c4 or c3_f
            if c1_f:
                c1_vals.append(float(c1_f))
            if c2_f:
                c2_vals.append(float(c2_f))
            if c3_f:
                c3_vals.append(float(c3_f))
            if c4_f:
                c4_vals.append(float(c4_f))
            if c3_f and c4_f:
                move_3c_4c_vals.append(float(c3_f) - float(c4_f))
            if c4_f and s.get("ord"):
                stretch_gains.append(float(c4_f) - float(s["ord"]))
            if any(x for x in (c1, c2, c3, c4)):
                last_c = f"{c1 or '-'}-{c2 or '-'}-{c3 or '-'}-{c4 or '-'}"

        # Final time at same distance if available, else most recent race time
        same_dist_times = [s["rc_time"] for s in secs if s.get("rc_time") and s.get("rc_dist") == rc_dist]
        best_dist_time = min(same_dist_times) if same_dist_times else None
        last_time = None
        for s in reversed(recent):
            if s.get("rc_time"):
                last_time = s["rc_time"]
                break

        return {
            "avg_s1f": round(float(np.mean(s1fs)), 1) if s1fs else None,
            "avg_g3f": round(float(np.mean(g3fs)), 1) if g3fs else None,
            "avg_g1f": round(float(np.mean(g1fs)), 1) if g1fs else None,
            "avg_speed_mps": round(float(np.mean(speeds)), 2) if speeds else None,
            "last_corners": last_c,
            "avg_c1": float(np.mean(c1_vals)) if c1_vals else None,
            "avg_c2": float(np.mean(c2_vals)) if c2_vals else None,
            "avg_c3": float(np.mean(c3_vals)) if c3_vals else None,
            "avg_c4": float(np.mean(c4_vals)) if c4_vals else None,
            "avg_move_3c_4c": float(np.mean(move_3c_4c_vals)) if move_3c_4c_vals else 0.0,
            "avg_stretch_gain": float(np.mean(stretch_gains)) if stretch_gains else 0.0,
            "last_final_time": round(float(last_time), 2) if last_time else None,
            "best_dist_time": round(float(best_dist_time), 2) if best_dist_time else None,
            "recent_finishes": recent_finishes,
        }

    def get_entity_features(self, row: dict[str, Any], is_training: bool = False) -> dict[str, float]:
        hr_key = self._horse_key(row)
        sire_key = str(row.get("sire_name") or "").strip() or self.horse_sire.get(hr_key, "")
        jk_key = str(row.get("jk_name") or "")
        tr_key = str(row.get("tr_name") or "")
        rc_dt = _parse_date(str(row.get("rc_date", "20260101")))
        rc_dist = int(row.get("rc_dist", 1200) or 1200)
        dist_cat_ko, _ = get_distance_category(rc_dist)
        cond = str(row.get("track_cond", "양호") or "양호")

        # Strict point-in-time filter (dt < rc_dt) so re-predicting a past race after results sync
        # produces 100% identical pre-race features with zero post-race/future leakage!
        h_hist = [r for r in self.horse.get(hr_key, []) if r[0] < rc_dt]
        n_h = len(h_hist)
        if n_h > 0:
            ords = [r[1] for r in h_hist]
            wins = sum(1 for o in ords if o == 1)
            top3 = sum(1 for o in ords if o <= 3)
            hr_win_rate = _smoothed_rate(wins, n_h, 0.10, 4.0)
            hr_top3_rate = _smoothed_rate(top3, n_h, 0.30, 4.0)
            hr_avg_ord = float(np.mean(ords))

            # Recency-weighted EMA of finish order (alpha=0.45 weights latest races heavier)
            ema_ord = float(ords[0])
            for o in ords[1:]:
                ema_ord = 0.45 * float(o) + 0.55 * ema_ord
            hr_ema_ord = ema_ord

            recent3 = ords[-3:]
            hr_recent3_avg_ord = float(np.mean(recent3))
            hr_recent3_top3_rate = _smoothed_rate(
                sum(1 for o in recent3 if o <= 3), len(recent3), hr_top3_rate, 2.0
            )

            dist_ords = [r[1] for r in h_hist if r[2] == dist_cat_ko]
            hr_dist_cat_top3_rate = _smoothed_rate(
                sum(1 for o in dist_ords if o <= 3), len(dist_ords), hr_top3_rate, 3.0
            )

            cond_ords = [r[1] for r in h_hist if r[3] == cond]
            hr_cond_top3_rate = _smoothed_rate(
                sum(1 for o in cond_ords if o <= 3), len(cond_ords), hr_top3_rate, 3.0
            )

            days_since = max(1, (rc_dt - h_hist[-1][0]).days)
            days_since = min(days_since, 240)
            is_layoff = 1.0 if days_since >= 60 else 0.0
        else:
            hr_win_rate = 0.10
            hr_top3_rate = 0.30
            hr_avg_ord = 5.5
            hr_ema_ord = 5.5
            hr_recent3_avg_ord = 5.5
            hr_recent3_top3_rate = 0.30
            hr_dist_cat_top3_rate = 0.30
            hr_cond_top3_rate = 0.30
            days_since = 35
            is_layoff = 0.0

        # Pedigree / Sire bloodline stats (말혈통) — strictly point-in-time dt < rc_dt
        s_hist = [(o, dc) for dt, o, dc in self.sire.get(sire_key, []) if dt < rc_dt] if sire_key else []
        n_s = len(s_hist)
        sire_win_rate = _smoothed_rate(sum(1 for o, _ in s_hist if o == 1), n_s, 0.10, 12.0)
        sire_top3_rate = _smoothed_rate(sum(1 for o, _ in s_hist if o <= 3), n_s, 0.30, 12.0)
        s_dist = [o for o, dc in s_hist if dc == dist_cat_ko]
        sire_dist_top3_rate = _smoothed_rate(
            sum(1 for o in s_dist if o <= 3), len(s_dist), sire_top3_rate, 6.0
        )

        # Jockey & Trainer (strictly point-in-time dt < rc_dt: overall, last-30-day, track-specific, and horse-jockey pair)
        meet_i = int(row.get("meet") or 1)
        j_hist = [r for r in self.jockey.get(jk_key, []) if r[0] < rc_dt]
        n_j = len(j_hist)
        jk_win_rate = _smoothed_rate(sum(1 for _, o, _ in j_hist if o == 1), n_j, 0.10, 10.0)
        jk_top3_rate = _smoothed_rate(sum(1 for _, o, _ in j_hist if o <= 3), n_j, 0.30, 10.0)

        j_30 = [o for dt, o, _ in j_hist if 0 < (rc_dt - dt).days <= 30]
        jk_recent30_win_rate = _smoothed_rate(sum(1 for o in j_30 if o == 1), len(j_30), jk_win_rate, 6.0)

        j_trk = [o for _, o, m in j_hist if m == meet_i]
        jk_track_win_rate = _smoothed_rate(sum(1 for o in j_trk if o == 1), len(j_trk), jk_win_rate, 6.0)

        hj_hist = [o for dt, o in self.hr_jk.get((hr_key, jk_key), []) if dt < rc_dt] if (hr_key and jk_key) else []
        hr_jk_top3_rate = _smoothed_rate(
            sum(1 for o in hj_hist if o <= 3), len(hj_hist), (hr_top3_rate + jk_top3_rate) / 2.0, 3.0
        )

        t_hist = [r for r in self.trainer.get(tr_key, []) if r[0] < rc_dt]
        n_t = len(t_hist)
        tr_win_rate = _smoothed_rate(sum(1 for _, o in t_hist if o == 1), n_t, 0.10, 10.0)
        tr_top3_rate = _smoothed_rate(sum(1 for _, o in t_hist if o <= 3), n_t, 0.30, 10.0)

        t_30 = [o for dt, o in t_hist if 0 < (rc_dt - dt).days <= 30]
        tr_recent30_win_rate = _smoothed_rate(sum(1 for o in t_30 if o == 1), len(t_30), tr_win_rate, 6.0)

        c_hist = [o for dt, o in self.combo.get((jk_key, tr_key), []) if dt < rc_dt]
        jk_tr_top3_rate = _smoothed_rate(
            sum(1 for o in c_hist if o <= 3), len(c_hist), (jk_top3_rate + tr_top3_rate) / 2.0, 5.0
        )

        # Merge KRA's official lifetime & 1-year career record (rc_cnt_t / ord1_cnt_t)
        # ONLY during live pre-race inference (entrySheet_2).
        # During historical training/validation (getracedetailresult), rc_cnt_t / ord1_cnt_t
        # already include post-race/current wins, which would cause target leakage!
        if not is_training:
            api_starts = int(row.get("rc_cnt_t") or 0) if not pd.isna(row.get("rc_cnt_t", 0)) else 0
            api_wins = int(row.get("ord1_cnt_t") or 0) if not pd.isna(row.get("ord1_cnt_t", 0)) else 0
            api_ord2 = int(row.get("ord2_cnt_t") or 0) if not pd.isna(row.get("ord2_cnt_t", 0)) else 0
            api_ord3 = int(row.get("ord3_cnt_t") or 0) if not pd.isna(row.get("ord3_cnt_t", 0)) else 0
            api_top3 = api_wins + api_ord2 + api_ord3
            api_starts_y = int(row.get("rc_cnt_y") or 0) if not pd.isna(row.get("rc_cnt_y", 0)) else 0
            api_wins_y = int(row.get("ord1_cnt_y") or 0) if not pd.isna(row.get("ord1_cnt_y", 0)) else 0
        else:
            api_starts = api_wins = api_ord2 = api_ord3 = api_top3 = api_starts_y = api_wins_y = 0

        eff_starts = max(n_h, api_starts)
        if not is_training and api_starts > n_h and api_starts > 0:
            hr_win_rate = _smoothed_rate(api_wins, api_starts, 0.08, 4.0)
            hr_top3_rate = _smoothed_rate(api_top3, api_starts, 0.25, 4.0)
            eff_wins = api_wins
        else:
            eff_wins = sum(1 for r in h_hist if r[1] == 1)

        if not is_training and api_starts_y > 0:
            hr_1yr_win_rate = _smoothed_rate(api_wins_y, api_starts_y, 0.08, 3.0)
        else:
            # Strictly chronological 1-year win rate from tracker history only
            h_1yr = [r[1] for r in h_hist if 0 <= (rc_dt - r[0]).days <= 365]
            hr_1yr_win_rate = _smoothed_rate(sum(1 for o in h_1yr if o == 1), len(h_1yr), hr_win_rate, 3.0)

        # Jockey change & upgrade delta (기수 교체 및 승률 상승폭) — strictly point-in-time dt < rc_dt
        prior_jks = [jk for dt, jk in self.horse_jockey_hist.get(hr_key, []) if dt < rc_dt]
        prev_jk = prior_jks[-1] if prior_jks else ""
        if prev_jk and jk_key and prev_jk != jk_key:
            jk_changed = 1.0
            prev_j_hist = [r for r in self.jockey.get(prev_jk, []) if r[0] < rc_dt]
            prev_jk_win_rate = _smoothed_rate(sum(1 for _, o, _ in prev_j_hist if o == 1), len(prev_j_hist), 0.10, 10.0)
            jk_upgrade_delta = jk_win_rate - prev_jk_win_rate
        else:
            jk_changed = 0.0
            jk_upgrade_delta = 0.0

        # Flag horses with 6+ starts and 0 wins (or 8+ starts in last year with 0 wins)
        hr_winless_long = 1.0 if ((eff_starts >= 6 and eff_wins == 0) or (api_starts_y >= 6 and api_wins_y == 0)) else 0.0

        sec_sum = self.get_sectional_summary(row)
        default_speed = 13.8 if int(row.get("meet") or 1) == 2 else 15.8

        return {
            "hr_starts": float(eff_starts),
            "hr_win_rate": hr_win_rate,
            "hr_top3_rate": hr_top3_rate,
            "hr_1yr_win_rate": hr_1yr_win_rate,
            "hr_winless_long": hr_winless_long,
            "hr_avg_ord": hr_avg_ord,
            "hr_ema_ord": hr_ema_ord,
            "hr_recent3_avg_ord": hr_recent3_avg_ord,
            "hr_recent3_top3_rate": hr_recent3_top3_rate,
            "hr_dist_cat_top3_rate": hr_dist_cat_top3_rate,
            "hr_cond_top3_rate": hr_cond_top3_rate,
            "_raw_s1f": float(sec_sum["avg_s1f"]) if sec_sum["avg_s1f"] is not None else 13.8,
            "_raw_g3f": float(sec_sum["avg_g3f"]) if sec_sum["avg_g3f"] is not None else 37.8,
            "_raw_g1f": float(sec_sum["avg_g1f"]) if sec_sum["avg_g1f"] is not None else 13.1,
            "_hist_c1": sec_sum.get("avg_c1"),
            "_hist_c2": sec_sum.get("avg_c2"),
            "_hist_c3": sec_sum.get("avg_c3"),
            "_hist_c4": sec_sum.get("avg_c4"),
            "_hist_move_3c_4c": float(sec_sum.get("avg_move_3c_4c", 0.0)),
            "stretch_stamina_gain": float(sec_sum.get("avg_stretch_gain", 0.0)),
            "hr_avg_speed_mps": float(sec_sum["avg_speed_mps"]) if sec_sum["avg_speed_mps"] is not None else default_speed,
            "days_since_last_race": float(days_since),
            "is_layoff_horse": is_layoff,
            "sire_win_rate": sire_win_rate,
            "sire_top3_rate": sire_top3_rate,
            "sire_dist_top3_rate": sire_dist_top3_rate,
            "jk_starts": float(n_j),
            "jk_win_rate": jk_win_rate,
            "jk_top3_rate": jk_top3_rate,
            "jk_recent30_win_rate": jk_recent30_win_rate,
            "jk_track_win_rate": jk_track_win_rate,
            "hr_jk_top3_rate": hr_jk_top3_rate,
            "jk_changed": jk_changed,
            "jk_upgrade_delta": jk_upgrade_delta,
            "tr_starts": float(n_t),
            "tr_win_rate": tr_win_rate,
            "tr_recent30_win_rate": tr_recent30_win_rate,
            "tr_top3_rate": tr_top3_rate,
            "jk_tr_top3_rate": jk_tr_top3_rate,
        }

    def update_race(self, race_rows: list[dict[str, Any]]) -> None:
        n_runners = max(len(race_rows), 1)
        for row in race_rows:
            ord_val = row.get("ord")
            if ord_val is None or pd.isna(ord_val):
                continue
            ord_int = int(ord_val)
            hr_key = self._horse_key(row)
            sire_key = str(row.get("sire_name") or "").strip()
            jk_key = str(row.get("jk_name") or "")
            tr_key = str(row.get("tr_name") or "")
            rc_dt = _parse_date(str(row.get("rc_date", "20260101")))
            rc_dist = int(row.get("rc_dist", 1200) or 1200)
            dist_cat_ko, _ = get_distance_category(rc_dist)
            cond = str(row.get("track_cond", "양호") or "양호")

            # Use earliest real corner (1C -> 2C -> 3C -> 4C) for running style
            early_c = next(
                (
                    float(row.get(k))
                    for k in ("ord1c", "ord2c", "ord3c", "ord4c")
                    if row.get(k) is not None and not pd.isna(row.get(k)) and float(row.get(k)) > 0
                ),
                0.0,
            )
            if early_c > 0:
                early_rel = early_c / n_runners
            else:
                st = str(row.get("running_style") or "")
                early_rel = 0.2 if st == "선행" else (0.85 if st == "추입" else (0.5 if st == "선입" else 0.0))

            self.horse[hr_key].append((rc_dt, ord_int, dist_cat_ko, cond, early_rel))
            rc_time_val = row.get("rc_time")
            rc_time_f = float(rc_time_val) if rc_time_val is not None and not pd.isna(rc_time_val) and float(rc_time_val) > 10.0 else None
            speed_mps = (rc_dist / rc_time_f) if rc_time_f else None
            s1f_v = row.get("s1f")
            g3f_v = row.get("g3f")
            g1f_v = row.get("g1f")
            o1_v = row.get("ord1c")
            o2_v = row.get("ord2c")
            o3_v = row.get("ord3c")
            o4_v = row.get("ord4c")
            self.horse_sectionals[hr_key].append(
                {
                    "rc_dt": rc_dt,
                    "rc_dist": rc_dist,
                    "rc_time": rc_time_f,
                    "speed_mps": speed_mps,
                    "ord": ord_int,
                    "s1f": float(s1f_v) if s1f_v is not None and not pd.isna(s1f_v) and float(s1f_v) > 0 else None,
                    "g3f": float(g3f_v) if g3f_v is not None and not pd.isna(g3f_v) and float(g3f_v) > 0 else None,
                    "g1f": float(g1f_v) if g1f_v is not None and not pd.isna(g1f_v) and float(g1f_v) > 0 else None,
                    "ord1c": int(o1_v) if o1_v is not None and not pd.isna(o1_v) and int(o1_v) > 0 else None,
                    "ord2c": int(o2_v) if o2_v is not None and not pd.isna(o2_v) and int(o2_v) > 0 else None,
                    "ord3c": int(o3_v) if o3_v is not None and not pd.isna(o3_v) and int(o3_v) > 0 else None,
                    "ord4c": int(o4_v) if o4_v is not None and not pd.isna(o4_v) and int(o4_v) > 0 else None,
                }
            )
            if sire_key:
                self.horse_sire[hr_key] = sire_key
                self.sire[sire_key].append((rc_dt, ord_int, dist_cat_ko))
            wg_hr_val = row.get("wg_hr")
            if wg_hr_val is not None and not pd.isna(wg_hr_val) and float(wg_hr_val) > 200:
                self.horse_last_weight[hr_key] = float(wg_hr_val)
            meet_i = int(row.get("meet") or 1)
            if jk_key:
                self.horse_jockey_hist[hr_key].append((rc_dt, jk_key))
                self.jockey[jk_key].append((rc_dt, ord_int, meet_i))
                if hr_key:
                    self.hr_jk[(hr_key, jk_key)].append((rc_dt, ord_int))
            if tr_key:
                self.trainer[tr_key].append((rc_dt, ord_int))
            if jk_key and tr_key:
                self.combo[(jk_key, tr_key)].append((rc_dt, ord_int))


def build_race_feature_rows(
    race_entries: list[dict[str, Any]],
    tracker: HistoricalStatsTracker,
    is_training: bool = False,
) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """
    Compute full feature matrix for a single race.
    Returns (X_df, resolved_styles_per_runner, pace_summary).
    When is_training=True, strictly excludes current-race corner positions and
    post-race API career totals to guarantee zero target leakage.
    """
    n = len(race_entries)
    if n == 0:
        return pd.DataFrame(columns=FEATURE_COLUMNS), [], {}

    ratings = np.array([float(r.get("rating") or 50.0) for r in race_entries], dtype=float)
    wg_budams = np.array([float(r.get("wg_budam") or 54.0) for r in race_entries], dtype=float)
    ent_feats_list = [tracker.get_entity_features(r, is_training=is_training) for r in race_entries]

    # Training / Fitness index: use explicit training_score when provided (>0),
    # otherwise compute a real composite fitness score (40–95) from form trend,
    # race spacing, trainer win rate, and weight stability.
    computed_train = []
    for r, ef in zip(race_entries, ent_feats_list):
        raw_ts = r.get("training_score")
        if raw_ts is not None and not pd.isna(raw_ts) and float(raw_ts) > 0:
            computed_train.append(float(raw_ts))
        else:
            days = ef["days_since_last_race"]
            spacing_bonus = 6.0 if 14 <= days <= 35 else (-8.0 if days >= 60 else 0.0)
            form_bonus = (5.5 - ef["hr_recent3_avg_ord"]) * 3.0 if ef["hr_starts"] > 0 else 0.0
            tr_bonus = (ef["tr_win_rate"] - 0.10) * 80.0
            wg_pen = -min(abs(float(r.get("wg_diff") or 0.0)) * 0.6, 8.0)
            score = float(np.clip(68.0 + spacing_bonus + form_bonus + tr_bonus + wg_pen, 45.0, 95.0))
            computed_train.append(round(score, 1))
    train_scores = np.array(computed_train, dtype=float)
    mean_rating = float(np.mean(ratings))
    max_rating = float(np.max(ratings))
    std_rating = float(np.std(ratings))
    if std_rating < 1e-6:
        std_rating = 1.0
    mean_budam = float(np.mean(wg_budams))
    mean_speed = float(np.mean([ef["hr_avg_speed_mps"] for ef in ent_feats_list]))
    mean_s1f = float(np.mean([ef["_raw_s1f"] for ef in ent_feats_list]))
    mean_g3f = float(np.mean([ef["_raw_g3f"] for ef in ent_feats_list]))
    mean_g1f = float(np.mean([ef["_raw_g1f"] for ef in ent_feats_list]))
    mean_hr_win = float(np.mean([ef["hr_win_rate"] for ef in ent_feats_list]))
    mean_jk_win = float(np.mean([ef["jk_win_rate"] for ef in ent_feats_list]))

    rating_ranks = pd.Series(ratings).rank(ascending=False, method="min").to_numpy()

    # Running styles & race pace scenario (전개 분석)
    styles = [tracker.infer_running_style(r, is_training=is_training) for r in race_entries]
    n_front = sum(1 for s in styles if s == "선행")
    n_stalker = sum(1 for s in styles if s == "선입")
    n_closer = sum(1 for s in styles if s == "추입")
    n_known_pace = n_front + n_stalker + n_closer

    if n_known_pace == 0:
        pace_label = "No Pace Data (Neutral) / 전개 데이터 없음 (중립)"
    elif n_front <= 1:
        pace_label = "Slow / Lone Speed (단독 선행 유리)"
    elif n_front >= 4:
        pace_label = "Fast / Hot Pace (하이페이스 — 추입 유리)"
    else:
        pace_label = "Balanced Pace (평균 페이스 — 선입 유리)"

    # Data completeness gate (how many runners have matched historical form & style)
    n_with_hist = sum(1 for ef in ent_feats_list if ef["hr_starts"] > 0)
    completeness_pct = round(
        ((n_with_hist / max(n, 1)) * 0.6 + (n_known_pace / max(n, 1)) * 0.4) * 100, 1
    )

    pace_summary = {
        "n_front": n_front,
        "n_stalker": n_stalker,
        "n_closer": n_closer,
        "n_known_pace": n_known_pace,
        "completeness_pct": completeness_pct,
        "pace_label": pace_label,
    }

    # Market implied probabilities
    raw_probs = []
    for r in race_entries:
        odds = r.get("win_odds")
        if odds is not None and not pd.isna(odds) and float(odds) > 1.0:
            raw_probs.append(1.0 / float(odds))
        else:
            raw_probs.append(np.nan)
    raw_probs_arr = np.array(raw_probs, dtype=float)
    if np.all(np.isnan(raw_probs_arr)):
        raw_probs_arr = np.full(n, 1.0 / n, dtype=float)
    else:
        med = float(np.nanmedian(raw_probs_arr))
        raw_probs_arr = np.where(np.isnan(raw_probs_arr), med, raw_probs_arr)

    norm_probs = raw_probs_arr / max(float(np.sum(raw_probs_arr)), 1e-9)
    odds_ranks = pd.Series(norm_probs).rank(ascending=False, method="min").to_numpy()

    rows = []
    for idx, r in enumerate(race_entries):
        ent_feats = ent_feats_list[idx]
        meet = int(r.get("meet") or 1)
        track = TRACKS.get(meet, TRACKS[1])
        chul_no = int(r.get("chul_no") or (idx + 1))
        rc_dist = int(r.get("rc_dist") or 1200)
        dist_cat_ko, _ = get_distance_category(rc_dist)
        is_sprint = 1.0 if dist_cat_ko == "단거리" else 0.0
        is_middle = 1.0 if dist_cat_ko == "중거리" else 0.0
        is_long = 1.0 if dist_cat_ko == "장거리" else 0.0

        cond = str(r.get("track_cond") or "양호")
        moisture_raw = r.get("moisture_pct")
        if moisture_raw is None or pd.isna(moisture_raw):
            lo, hi = MOISTURE_RANGE_BY_COND.get(cond, (6, 9))
            moisture_pct = float((lo + hi) // 2)
        else:
            moisture_pct = float(moisture_raw)

        weather = str(r.get("weather") or "맑음")
        weather_code = float(WEATHER_MAP.get(weather, 0))
        is_rain_snow = 1.0 if weather in ("비", "눈") else 0.0

        gate_rel = (chul_no - 1) / max(n - 1, 1)
        # Track-specific inside gate bias (stronger on sprints and Seoul/Jeju)
        track_gate_bias_score = (1.0 - gate_rel) * track["inside_gate_bias"] * (1.4 if is_sprint else 0.7)

        style = styles[idx]
        is_front = 1.0 if style == "선행" else 0.0
        is_stalker = 1.0 if style == "선입" else 0.0
        is_closer = 1.0 if style == "추입" else 0.0

        # Pace interactions (stay neutral 0.0 when no pace data exists)
        pace_front_adv = 0.0
        if n_known_pace > 0 and is_front:
            pace_front_adv = 1.0 if n_front <= 1 else (-1.0 if n_front >= 4 else 0.0)
        pace_closer_adv = 1.0 if (n_known_pace > 0 and is_closer and n_front >= 4) else 0.0
        moisture_front_inter = is_front * (1.0 if moisture_pct >= 12.0 else 0.0)

        # Track characteristics x Pace fit (서울/제주=선행, 부산=추입, 영천=선입)
        pace_bias = track["pace_bias"]
        if (pace_bias == "front" and is_front) or (pace_bias == "closer" and is_closer) or (pace_bias == "balanced" and is_stalker):
            track_pace_fit = 1.0
        else:
            track_pace_fit = 0.0

        wg_diff = float(r.get("wg_diff") or 0.0)
        wg_hr_val = float(r.get("wg_hr") or (315.0 if meet == 2 else 480.0))
        hr_key = tracker._horse_key(r)
        if wg_diff == 0.0 and hr_key in tracker.horse_last_weight and wg_hr_val not in (475.0, 310.0, 480.0, 315.0):
            wg_diff = round(wg_hr_val - tracker.horse_last_weight[hr_key], 1)

        ent_clean = {k: v for k, v in ent_feats.items() if not k.startswith("_")}

        # Process 1C-4C corner features:
        # - During training/validation (is_training=True), use ONLY historical prior-race corners
        #   so we NEVER peek at the current race's own 4th-corner position!
        # - During live prediction / What-If (is_training=False), explicit inputs override history.
        def _opt_pos(val: Any) -> float | None:
            if val is not None and not pd.isna(val) and float(val) > 0:
                return float(val)
            return None

        if is_training:
            c1_raw = ent_feats.get("_hist_c1")
            c2_raw = ent_feats.get("_hist_c2")
            c3_raw = ent_feats.get("_hist_c3")
            c4_raw = ent_feats.get("_hist_c4")
        else:
            c1_raw = _opt_pos(r.get("ord1c")) or ent_feats.get("_hist_c1")
            c2_raw = _opt_pos(r.get("ord2c")) or ent_feats.get("_hist_c2")
            c3_raw = _opt_pos(r.get("ord3c")) or ent_feats.get("_hist_c3")
            c4_raw = _opt_pos(r.get("ord4c")) or ent_feats.get("_hist_c4")

        c1_p = c1_raw or c2_raw or c3_raw or c4_raw
        c2_p = c2_raw or c1_raw or c3_raw or c4_raw
        c3_p = c3_raw or c4_raw or c2_p
        c4_p = c4_raw or c3_p

        if c3_p is not None and c4_p is not None:
            corner_move_3c_4c = c3_p - c4_p  # Positive = gaining positions into 4C (closing power)
        else:
            corner_move_3c_4c = float(ent_feats.get("_hist_move_3c_4c", 0.0))

        early_position_avg = ((c1_p + c2_p) / 2.0) / max(n, 1) if (c1_p and c2_p) else 0.5
        c4_pos_pct = (c4_p / max(n, 1)) if c4_p else 0.5

        feat = {
            "meet": float(meet),
            "track_stretch_m": float(track["stretch_m"]),
            "track_inside_bias": float(track["inside_gate_bias"]),
            "rc_dist": float(rc_dist),
            "is_sprint": is_sprint,
            "is_middle": is_middle,
            "is_long": is_long,
            "weather_code": weather_code,
            "is_rain_snow": is_rain_snow,
            "track_cond_code": float(COND_MAP.get(cond, 1)),
            "moisture_pct": moisture_pct,
            "n_runners": float(n),
            "chul_no": float(chul_no),
            "gate_rel": gate_rel,
            "track_gate_bias_score": track_gate_bias_score,
            "age": float(r.get("age") or 4),
            "sex_code": float(SEX_MAP.get(str(r.get("sex") or "수"), 0)),
            "rating": float(ratings[idx]),
            "rating_rel": float(ratings[idx] - mean_rating),
            "rating_z": float((ratings[idx] - mean_rating) / std_rating),
            "rating_diff_to_top": float(ratings[idx] - max_rating),
            "rating_rank": float(rating_ranks[idx]),
            "wg_budam": float(wg_budams[idx]),
            "wg_budam_rel": float(wg_budams[idx] - mean_budam),
            "wg_hr": wg_hr_val,
            "wg_diff": wg_diff,
            "abs_wg_diff": abs(wg_diff),
            "is_front_runner": is_front,
            "is_stalker": is_stalker,
            "is_closer": is_closer,
            "pace_front_advantage": pace_front_adv,
            "pace_closer_advantage": pace_closer_adv,
            "moisture_front_interaction": moisture_front_inter,
            "track_pace_fit": track_pace_fit,
            **ent_clean,
            "hr_win_rate_rel": float(ent_feats["hr_win_rate"] - mean_hr_win),
            "jk_win_rate_rel": float(ent_feats["jk_win_rate"] - mean_jk_win),
            "s1f_rel": float(ent_feats["_raw_s1f"] - mean_s1f),
            "g3f_rel": float(ent_feats["_raw_g3f"] - mean_g3f),
            "g1f_rel": float(ent_feats["_raw_g1f"] - mean_g1f),
            "corner_move_3c_4c": float(corner_move_3c_4c),
            "early_position_avg": float(early_position_avg),
            "c4_pos_pct": float(c4_pos_pct),
            "hr_speed_rel": float(ent_feats["hr_avg_speed_mps"] - mean_speed),
            "implied_prob": float(raw_probs_arr[idx]),
            "implied_prob_norm": float(norm_probs[idx]),
            "odds_rank": float(odds_ranks[idx]),
        }
        rows.append(feat)

    # Attach display-only fitness scores in pace_summary so UI can render Fitness (/100) without double-counting in ML
    pace_summary["display_fitness"] = [round(float(x), 1) for x in train_scores]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS), styles, pace_summary


def build_training_dataset(
    history_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, HistoricalStatsTracker]:
    """
    Chronologically builds leak-free feature matrix for all historical races.
    Returns (X_df, meta_df, fitted_tracker).
    """
    df = history_df.copy()
    df = df.sort_values(["rc_date", "meet", "rc_no", "chul_no"]).reset_index(drop=True)

    tracker = HistoricalStatsTracker()
    feature_frames: list[pd.DataFrame] = []
    meta_rows: list[dict[str, Any]] = []

    for race_id, group in df.groupby("race_id", sort=False):
        race_entries = group.to_dict(orient="records")
        feats, _, _ = build_race_feature_rows(race_entries, tracker, is_training=True)
        feature_frames.append(feats)
        for r in race_entries:
            meta_rows.append(
                {
                    "race_id": race_id,
                    "rc_date": r["rc_date"],
                    "meet": r["meet"],
                    "rc_dist": int(r.get("rc_dist") or 1200),
                    "n_runners": len(race_entries),
                    "ord": int(r["ord"]),
                    "is_win": 1 if int(r["ord"]) == 1 else 0,
                    "is_top3": 1 if int(r["ord"]) <= 3 else 0,
                    "win_odds": r.get("win_odds"),
                }
            )
        tracker.update_race(race_entries)

    X_df = pd.concat(feature_frames, ignore_index=True)
    meta_df = pd.DataFrame(meta_rows)
    return X_df, meta_df, tracker
