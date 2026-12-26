"""
ML training, evaluation, and race prediction engine for KRA horse racing.

Uses a pure-NumPy dual statistical/ML ensemble (no blocked Cython DLLs):
1. Conditional Multinomial Logit (Bolton-Chapman / Benter Race Softmax Model)
   for Win probability (1st place / 단승) — directly optimizes race-level
   cross-entropy so probabilities naturally sum to 100% within every race.
2. L2-Regularized Logistic Model for Top-3 probability (Place/Show / 연승·복승).

Also computes:
- Fair odds vs Market odds Expected Value (EV) & Quarter-Kelly stake
- Top Exacta (쌍승), Quinella (복승), and Trifecta Box (삼복승) via Harville formula
- Permutation feature importance & per-runner explainability tags
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .demo_data import (
    RUNNING_STYLE_EN,
    TRACK_CONDITION_EN,
    TRACKS,
    WEATHER_EN,
    get_distance_category,
    generate_demo_dataset,
)
from .features import (
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    FUNDAMENTAL_FEATURE_COLUMNS,
    HistoricalStatsTracker,
    build_race_feature_rows,
    build_training_dataset,
)
from .storage import load_real_history_df

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "kra_model.joblib"


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class RaceSoftmaxModel:
    """
    Conditional Multinomial Logit (Benter / Bolton-Chapman model) trained with
    Adam + L2 regularization directly on race-level softmax log-likelihood.
    """

    def __init__(
        self,
        l2: float = 0.35,
        lr: float = 0.04,
        epochs: int = 240,
        feature_cols: list[str] | None = None,
    ) -> None:
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.feature_cols = feature_cols or FEATURE_COLUMNS
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.temperature_: float = 1.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        X_filled = np.where(np.isnan(X), self.mean_, X)
        return (X_filled - self.mean_) / self.std_

    def fit(self, X_df: pd.DataFrame, race_ids: pd.Series, y_win: pd.Series) -> "RaceSoftmaxModel":
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=True)
        y = y_win.to_numpy(dtype=float)

        # Precompute index slices per race for fast vectorized gradient steps
        race_groups: list[np.ndarray] = []
        for _, grp in pd.Series(race_ids).groupby(race_ids, sort=False):
            race_groups.append(grp.index.to_numpy())

        n_features = X.shape[1]
        n_races = max(len(race_groups), 1)
        w = np.zeros(n_features, dtype=float)
        m = np.zeros(n_features, dtype=float)
        v = np.zeros(n_features, dtype=float)
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.epochs + 1):
            scores = X @ w
            grad = np.zeros(n_features, dtype=float)
            for idxs in race_groups:
                s = scores[idxs]
                s = s - np.max(s)
                exp_s = np.exp(s)
                probs = exp_s / np.sum(exp_s)
                diff = probs - y[idxs]
                grad += X[idxs].T @ diff

            grad = grad / n_races + self.l2 * w
            m = b1 * m + (1 - b1) * grad
            v = b2 * v + (1 - b2) * (grad * grad)
            m_hat = m / (1 - b1**t)
            v_hat = v / (1 - b2**t)
            w -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

        self.weights_ = w
        return self

    def calibrate_temperature(self, X_val: pd.DataFrame, race_ids_val: pd.Series, y_win_val: np.ndarray) -> float:
        """Tune softmax temperature T on held-out validation races to minimize log-loss (prevents 99%/0% overconfidence)."""
        X_raw = X_val[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        raw_scores = X @ self.weights_
        groups = [
            grp.index.to_numpy()
            for _, grp in pd.Series(race_ids_val).reset_index(drop=True).groupby(
                race_ids_val.reset_index(drop=True), sort=False
            )
        ]

        best_t = 1.0
        best_loss = float("inf")
        for t in (0.7, 0.85, 1.0, 1.25, 1.5, 1.8, 2.2, 2.8, 3.5, 4.5):
            probs = np.zeros(len(X), dtype=float)
            for idxs in groups:
                s = raw_scores[idxs] / t
                s = s - np.max(s)
                exp_s = np.exp(s)
                probs[idxs] = exp_s / np.sum(exp_s)
            loss = _binary_log_loss(y_win_val, probs)
            if loss < best_loss:
                best_loss = loss
                best_t = t
        self.temperature_ = best_t
        return best_t

    def predict_race_probs(self, X_df: pd.DataFrame) -> np.ndarray:
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        t = getattr(self, "temperature_", 1.0) or 1.0
        scores = (X @ self.weights_) / t
        scores = scores - np.max(scores)
        exp_s = np.exp(scores)
        return exp_s / np.sum(exp_s)

    def predict_grouped_probs(self, X_df: pd.DataFrame, race_ids: pd.Series) -> np.ndarray:
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        t = getattr(self, "temperature_", 1.0) or 1.0
        scores = (X @ self.weights_) / t
        probs = np.zeros(len(X), dtype=float)
        for _, grp in pd.Series(race_ids).reset_index(drop=True).groupby(race_ids.reset_index(drop=True), sort=False):
            idxs = grp.index.to_numpy()
            s = scores[idxs] - np.max(scores[idxs])
            exp_s = np.exp(s)
            probs[idxs] = exp_s / np.sum(exp_s)
        return probs


class LogisticTop3Model:
    """L2-regularized Logistic Regression for Top-3 (Place/Show) probability."""

    def __init__(
        self,
        l2: float = 0.05,
        lr: float = 0.05,
        epochs: int = 260,
        feature_cols: list[str] | None = None,
    ) -> None:
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.feature_cols = feature_cols or FEATURE_COLUMNS
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        X_filled = np.where(np.isnan(X), self.mean_, X)
        return (X_filled - self.mean_) / self.std_

    def fit(self, X_df: pd.DataFrame, y_top3: pd.Series) -> "LogisticTop3Model":
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=True)
        y = y_top3.to_numpy(dtype=float)

        n_samples, n_features = X.shape
        w = np.zeros(n_features, dtype=float)
        b = 0.0
        m_w = np.zeros(n_features, dtype=float)
        v_w = np.zeros(n_features, dtype=float)
        m_b, v_b = 0.0, 0.0
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, self.epochs + 1):
            p = _sigmoid(X @ w + b)
            diff = p - y
            grad_w = (X.T @ diff) / n_samples + self.l2 * w
            grad_b = float(np.mean(diff))

            m_w = b1 * m_w + (1 - b1) * grad_w
            v_w = b2 * v_w + (1 - b2) * (grad_w * grad_w)
            m_b = b1 * m_b + (1 - b1) * grad_b
            v_b = b2 * v_b + (1 - b2) * (grad_b * grad_b)

            w -= self.lr * (m_w / (1 - b1**t)) / (np.sqrt(v_w / (1 - b2**t)) + eps)
            b -= self.lr * (m_b / (1 - b1**t)) / (np.sqrt(v_b / (1 - b2**t)) + eps)

        self.weights_ = w
        self.bias_ = b
        return self

    def predict_probs(self, X_df: pd.DataFrame) -> np.ndarray:
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        return _sigmoid(X @ self.weights_ + self.bias_)


@dataclass
class ModelBundle:
    win_model: RaceSoftmaxModel
    top3_model: LogisticTop3Model
    fundamental_win_model: RaceSoftmaxModel
    fundamental_top3_model: LogisticTop3Model
    tracker: HistoricalStatsTracker
    metrics: dict[str, Any]
    feature_importances: list[dict[str, Any]]
    training_summary: dict[str, Any]
    # Per-track separately trained & calibrated models: meet (1=Seoul, 2=Jeju, 3=Busan) -> dict of models
    track_models: dict[int, dict[str, Any]] | None = None
    # Legacy references kept for backward compatibility
    jeju_win_model: RaceSoftmaxModel | None = None
    jeju_top3_model: LogisticTop3Model | None = None
    jeju_fund_win_model: RaceSoftmaxModel | None = None
    jeju_fund_top3_model: LogisticTop3Model | None = None
    tb_win_model: RaceSoftmaxModel | None = None
    tb_top3_model: LogisticTop3Model | None = None
    tb_fund_win_model: RaceSoftmaxModel | None = None
    tb_fund_top3_model: LogisticTop3Model | None = None


def _brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_true - y_prob) ** 2))


def _binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _normalize_top3_probs(raw_probs: np.ndarray, n_runners: int) -> np.ndarray:
    target_sum = min(3.0, float(n_runners))
    clipped = np.clip(raw_probs, 1e-4, 0.99)
    scaled = clipped * (target_sum / clipped.sum())
    for _ in range(5):
        over = scaled > 0.98
        if not np.any(over):
            break
        excess = float(np.sum(scaled[over] - 0.98))
        scaled[over] = 0.98
        under = ~over
        if np.any(under) and np.sum(scaled[under]) > 0:
            scaled[under] += excess * (scaled[under] / np.sum(scaled[under]))
    return np.clip(scaled, 0.01, 0.98)


def _trifecta_reasons(horses: list[dict[str, Any]], track_en: str, track_ko: str) -> tuple[str, str]:
    """Generate concise English & Korean explanations for why a 3-horse Trifecta combo is strong."""
    avg_top3 = round(sum(h["top3_pct"] for h in horses) / len(horses), 1)
    styles = [h.get("running_style", "") for h in horses]
    has_front = "선행" in styles
    has_late = ("선입" in styles) or ("추입" in styles)

    # Pace synergy reason
    if has_front and has_late:
        pace_en = "Balanced pace mix (front speed + stalker/closer)"
        pace_ko = "전개 균형 우수 (선행 스피드 + 선입/추입 탄력 조합)"
    elif styles.count("선행") >= 2:
        pace_en = f"Strong early-speed group suited to {track_en}"
        pace_ko = f"{track_ko} 주로에 유리한 초반 선행 강세 조합"
    elif styles.count("추입") >= 2 or styles.count("선입") >= 2:
        pace_en = "Stalker/closer trio built for late stretch finish"
        pace_ko = "직선 주로 막판 탄력이 강한 선입·추입 조합"
    else:
        pace_en = "Top-ranked trio by joint Harville finish probability"
        pace_ko = "하빌(Harville) 결합 확률 기준 최상위 3두 조합"

    # Highlight strongest jockey / speed / form edge among the 3
    best_jk = max(horses, key=lambda h: h.get("jk_win_rate", 0))
    best_win = max(horses, key=lambda h: h.get("win_pct", 0))
    extras_en = [f"Avg Top-3 prob {avg_top3}%", f"Anchor #{best_win['chul_no']} ({best_win['win_pct']}% W)"]
    extras_ko = [f"3두 평균 연승률 {avg_top3}%", f"축마 #{best_win['chul_no']} {best_win['hr_name']} (단승 {best_win['win_pct']}%)"]

    if best_jk.get("jk_win_rate", 0) >= 14.0:
        extras_en.append(f"Top jockey {best_jk['jk_name']} ({best_jk['jk_win_rate']}%)")
        extras_ko.append(f"상위 기수 {best_jk['jk_name']} ({best_jk['jk_win_rate']}%)")

    return (
        f"{pace_en} • {' • '.join(extras_en)}",
        f"{pace_ko} • {' • '.join(extras_ko)}",
    )


def _harville_exotics(
    runners: list[dict[str, Any]],
    track_en: str = "Seoul",
    track_ko: str = "서울",
) -> dict[str, list[dict[str, Any]]]:
    """Compute top Quinella (복승), Exacta (쌍승), and Trifecta Box (삼복승) via Harville model."""
    top_pool = sorted(runners, key=lambda r: r["win_prob"], reverse=True)[:6]
    exactas = []
    quinellas_map: dict[tuple[int, int], float] = {}
    by_no = {r["chul_no"]: r for r in top_pool}
    name_by_no = {r["chul_no"]: r["hr_name"] for r in top_pool}

    for i, a in enumerate(top_pool):
        pa = a["win_prob"]
        denom_a = max(1.0 - pa, 1e-6)
        for j, b in enumerate(top_pool):
            if i == j:
                continue
            pb = b["win_prob"]
            p_ab = pa * (pb / denom_a)
            exactas.append(
                {
                    "combo": f"{a['chul_no']} → {b['chul_no']}",
                    "horses": f"{a['hr_name']} → {b['hr_name']}",
                    "prob": round(p_ab * 100, 1),
                    "fair_odds": round(1.0 / max(p_ab, 1e-4), 1),
                }
            )
            pair = (min(a["chul_no"], b["chul_no"]), max(a["chul_no"], b["chul_no"]))
            quinellas_map[pair] = quinellas_map.get(pair, 0.0) + p_ab

    exactas.sort(key=lambda x: x["prob"], reverse=True)
    quinellas = [
        {
            "combo": f"{a} - {b}",
            "horses": f"{name_by_no[a]} / {name_by_no[b]}",
            "prob": round(p * 100, 1),
            "fair_odds": round(1.0 / max(p, 1e-4), 1),
        }
        for (a, b), p in sorted(quinellas_map.items(), key=lambda kv: kv[1], reverse=True)
    ]

    trifecta_map: dict[tuple[int, int, int], float] = {}
    top5 = top_pool[:5]
    for i, a in enumerate(top5):
        pa = a["win_prob"]
        da = max(1.0 - pa, 1e-6)
        for j, b in enumerate(top5):
            if j == i:
                continue
            pb = b["win_prob"]
            dab = max(1.0 - pa - pb, 1e-6)
            for k, c in enumerate(top5):
                if k in (i, j):
                    continue
                pc = c["win_prob"]
                p_abc = pa * (pb / da) * (pc / dab)
                tri = tuple(sorted((a["chul_no"], b["chul_no"], c["chul_no"])))
                trifecta_map[tri] = trifecta_map.get(tri, 0.0) + p_abc

    trifectas = []
    for (a, b, c), p in sorted(trifecta_map.items(), key=lambda kv: kv[1], reverse=True)[:5]:
        reason_en, reason_ko = _trifecta_reasons([by_no[a], by_no[b], by_no[c]], track_en, track_ko)
        trifectas.append(
            {
                "combo": f"{a} - {b} - {c}",
                "horses": f"{name_by_no[a]} / {name_by_no[b]} / {name_by_no[c]}",
                "prob": round(p * 100, 1),
                "fair_odds": round(1.0 / max(p, 1e-4), 1),
                "reason_en": reason_en,
                "reason_ko": reason_ko,
            }
        )

    return {
        "quinella": quinellas[:5],
        "exacta": exactas[:5],
        "trifecta": trifectas,
    }


def _explain_runner(feat_row: pd.Series, style: str) -> list[str]:
    tags: list[str] = []
    if feat_row["hr_winless_long"] >= 1.0:
        tags.append(f"0 Wins ({int(feat_row['hr_starts'])}전 무승)")
    if feat_row["is_layoff_horse"] >= 1.0:
        tags.append(f"휴양마 ({int(feat_row['days_since_last_race'])}d off)")
    if feat_row["pace_front_advantage"] > 0:
        tags.append("Lone Speed (단독선행)")
    elif feat_row["pace_closer_advantage"] > 0:
        tags.append("Pace Fits Closer (추입유리)")
    if feat_row["track_pace_fit"] > 0:
        tags.append(f"Track Fit ({style})")
    if feat_row["moisture_front_interaction"] > 0:
        tags.append(f"Wet Speed ({int(feat_row['moisture_pct'])}%)")
    if feat_row["jk_upgrade_delta"] >= 0.04:
        tags.append(f"Jockey Upgrade (+{feat_row['jk_upgrade_delta']*100:.0f}%)")
    if feat_row["sire_top3_rate"] >= 0.36:
        tags.append("Strong Bloodline (혈통)")
    if feat_row["rating_rank"] <= 2:
        tags.append(f"Top Rating (#{int(feat_row['rating_rank'])})")
    if feat_row["hr_recent3_avg_ord"] <= 3.0 and feat_row["hr_starts"] >= 2:
        tags.append(f"Hot Form ({feat_row['hr_recent3_avg_ord']:.1f})")
    if feat_row["jk_win_rate"] >= 0.14:
        tags.append(f"Top Jockey ({feat_row['jk_win_rate']*100:.0f}%)")
    if feat_row["hr_dist_cat_top3_rate"] >= 0.42 and feat_row["hr_starts"] >= 2:
        tags.append("Distance Fit (거리적성)")
    if feat_row["chul_no"] <= 3 and feat_row["is_sprint"] > 0:
        tags.append("Inside Gate Edge")
    if not tags:
        tags.append("Balanced Profile")
    return tags[:4]


def _compute_permutation_importance(
    model: RaceSoftmaxModel,
    X_val: pd.DataFrame,
    race_ids_val: pd.Series,
    y_win_val: np.ndarray,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    base_probs = model.predict_grouped_probs(X_val, race_ids_val)
    base_loss = _binary_log_loss(y_win_val, base_probs)

    deltas = []
    for col in FEATURE_COLUMNS:
        col_deltas = []
        for _ in range(3):
            X_perm = X_val.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            p = model.predict_grouped_probs(X_perm, race_ids_val)
            col_deltas.append(max(0.0, _binary_log_loss(y_win_val, p) - base_loss))
        deltas.append(float(np.mean(col_deltas)))

    # Blend with standardized weight magnitudes if permutation noise is sparse
    w_abs = np.abs(model.weights_)
    imp_arr = np.array(deltas, dtype=float)
    if imp_arr.sum() < 1e-6:
        imp_arr = w_abs
    imp_total = float(imp_arr.sum()) or 1.0

    return sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "importance": round(float(val / imp_total * 100), 1),
            }
            for col, val in zip(FEATURE_COLUMNS, imp_arr)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:10]


def train_model(
    history_df: pd.DataFrame | None = None,
    save: bool = True,
    data_source: str | None = None,
) -> ModelBundle:
    if history_df is None:
        real_df = load_real_history_df()
        if len(real_df) >= 20 and real_df["race_id"].nunique() >= 3:
            history_df = real_df
            data_source = "real"
        else:
            history_df, _ = generate_demo_dataset()
            data_source = "demo"
    elif data_source is None:
        data_source = "real"

    X_df, meta_df, full_tracker = build_training_dataset(history_df)

    # Temporal split: first 80% of unique dates (or races if only 1 date) for training, last 20% for validation
    unique_dates = sorted(meta_df["rc_date"].unique())
    if len(unique_dates) >= 2:
        split_idx = max(1, int(len(unique_dates) * 0.80))
        if split_idx >= len(unique_dates):
            split_idx = len(unique_dates) - 1
        train_dates = set(unique_dates[:split_idx])
        val_mask = ~meta_df["rc_date"].isin(train_dates)
    else:
        unique_races = list(meta_df["race_id"].unique())
        split_idx = max(1, int(len(unique_races) * 0.80))
        if split_idx >= len(unique_races):
            split_idx = max(1, len(unique_races) - 1)
        train_races = set(unique_races[:split_idx])
        val_mask = ~meta_df["race_id"].isin(train_races)
    train_mask = ~val_mask

    X_train = X_df[train_mask].reset_index(drop=True)
    X_val = X_df[val_mask].reset_index(drop=True)
    meta_train = meta_df[train_mask].reset_index(drop=True)
    meta_val = meta_df[val_mask].reset_index(drop=True)

    win_model_eval = RaceSoftmaxModel().fit(X_train, meta_train["race_id"], meta_train["is_win"])
    cal_t_full = win_model_eval.calibrate_temperature(X_val, meta_val["race_id"], meta_val["is_win"].to_numpy(dtype=float))
    fund_eval = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_train, meta_train["race_id"], meta_train["is_win"]
    )
    cal_t_fund = fund_eval.calibrate_temperature(X_val, meta_val["race_id"], meta_val["is_win"].to_numpy(dtype=float))
    top3_model_eval = LogisticTop3Model().fit(X_train, meta_train["is_top3"])

    val_win_probs = win_model_eval.predict_grouped_probs(X_val, meta_val["race_id"])
    val_top3_probs = top3_model_eval.predict_probs(X_val)

    meta_val["pred_win"] = val_win_probs
    meta_val["pred_top3"] = val_top3_probs

    top1_hits = 0
    top1_in_top3 = 0
    top3_overlap_sum = 0.0
    n_val_races = 0
    total_staked = 0.0
    total_returned = 0.0
    winning_odds_list: list[float] = []

    by_track_acc: dict[int, dict[str, Any]] = {}
    by_month_acc: dict[str, dict[str, Any]] = {}

    for _, grp in meta_val.groupby("race_id", sort=False):
        pick_idx = grp["pred_win"].idxmax()
        actual_ord = int(meta_val.loc[pick_idx, "ord"])
        meet_i = int(grp["meet"].iloc[0])
        ym = str(grp["rc_date"].iloc[0])[:6]
        pick_odds = meta_val.loc[pick_idx, "win_odds"]
        has_odds = pick_odds is not None and not pd.isna(pick_odds) and float(pick_odds) > 1.0
        odds_f = float(pick_odds) if has_odds else 0.0

        is_hit = 1 if actual_ord == 1 else 0
        is_place = 1 if actual_ord <= 3 else 0
        if is_hit:
            top1_hits += 1
            if has_odds:
                winning_odds_list.append(odds_f)
        if is_place:
            top1_in_top3 += 1
        if has_odds:
            total_staked += 1.0
            if is_hit:
                total_returned += odds_f

        pred_top3_idxs = set(grp.nlargest(3, "pred_top3").index.tolist())
        actual_top3_idxs = set(grp[grp["ord"] <= 3].index.tolist())
        top3_overlap_sum += len(pred_top3_idxs & actual_top3_idxs) / 3.0
        n_val_races += 1

        # Per-track accumulation
        bt = by_track_acc.setdefault(
            meet_i,
            {"races": 0, "wins": 0, "places": 0, "staked": 0.0, "returned": 0.0, "y": [], "p": []},
        )
        bt["races"] += 1
        bt["wins"] += is_hit
        bt["places"] += is_place
        if has_odds:
            bt["staked"] += 1.0
            if is_hit:
                bt["returned"] += odds_f
        bt["y"].extend(grp["is_win"].to_list())
        bt["p"].extend(grp["pred_win"].to_list())

        # Monthly trend accumulation
        bm = by_month_acc.setdefault(ym, {"races": 0, "wins": 0, "places": 0, "y": [], "p": []})
        bm["races"] += 1
        bm["wins"] += is_hit
        bm["places"] += is_place
        bm["y"].extend(grp["is_win"].to_list())
        bm["p"].extend(grp["pred_win"].to_list())

    y_win_val = meta_val["is_win"].to_numpy(dtype=float)
    y_top3_val = meta_val["is_top3"].to_numpy(dtype=float)

    by_track_metrics = []
    for m_id in sorted(by_track_acc.keys()):
        d = by_track_acc[m_id]
        tr = TRACKS.get(m_id, {"name_en": f"Track {m_id}", "name_ko": str(m_id)})
        roi = round(((d["returned"] - d["staked"]) / d["staked"]) * 100, 1) if d["staked"] > 0 else None
        y_arr = np.array(d["y"], dtype=float)
        p_arr = np.array(d["p"], dtype=float)
        by_track_metrics.append(
            {
                "meet": m_id,
                "track_en": tr["name_en"],
                "track_ko": tr["name_ko"],
                "races": d["races"],
                "win_pct": round(d["wins"] / max(d["races"], 1) * 100, 1),
                "place_pct": round(d["places"] / max(d["races"], 1) * 100, 1),
                "roi_pct": roi,
                "brier": round(_brier_score(y_arr, p_arr), 4),
                "log_loss": round(_binary_log_loss(y_arr, p_arr), 4),
            }
        )

    # Market-implied baseline comparison on held-out validation races
    mkt_probs_val = X_val["implied_prob_norm"].to_numpy(dtype=float)
    meta_val["mkt_prob"] = mkt_probs_val
    mkt_hits = 0
    for _, grp in meta_val.groupby("race_id", sort=False):
        if int(meta_val.loc[grp["mkt_prob"].idxmax(), "ord"]) == 1:
            mkt_hits += 1
    mkt_win_pct = round(mkt_hits / max(n_val_races, 1) * 100, 1)
    mkt_log_loss = round(_binary_log_loss(y_win_val, mkt_probs_val), 4)
    mkt_brier = round(_brier_score(y_win_val, mkt_probs_val), 4)

    monthly_trend = []
    for ym in sorted(by_month_acc.keys()):
        d = by_month_acc[ym]
        monthly_trend.append(
            {
                "month": f"{ym[:4]}-{ym[4:6]}" if len(ym) == 6 else ym,
                "races": d["races"],
                "win_pct": round(d["wins"] / max(d["races"], 1) * 100, 1),
                "place_pct": round(d["places"] / max(d["races"], 1) * 100, 1),
                "log_loss": round(_binary_log_loss(np.array(d["y"], dtype=float), np.array(d["p"], dtype=float)), 4),
            }
        )

    roi_overall = round(((total_returned - total_staked) / total_staked) * 100, 1) if total_staked > 0 else None
    avg_win_odds = round(float(np.mean(winning_odds_list)), 2) if winning_odds_list else None

    metrics = {
        "eval_type": "Held-out chronological validation (last 20% of dates)",
        "val_races": n_val_races,
        "top1_win_accuracy": round(top1_hits / max(n_val_races, 1) * 100, 1),
        "top1_place_accuracy": round(top1_in_top3 / max(n_val_races, 1) * 100, 1),
        "top3_precision": round(top3_overlap_sum / max(n_val_races, 1) * 100, 1),
        "win_brier_score": round(_brier_score(y_win_val, val_win_probs), 4),
        "win_log_loss": round(_binary_log_loss(y_win_val, val_win_probs), 4),
        "top3_brier_score": round(_brier_score(y_top3_val, val_top3_probs), 4),
        "flat_bet_roi_pct": roi_overall,
        "avg_winning_odds": avg_win_odds,
        "market_baseline_win_pct": mkt_win_pct,
        "market_baseline_log_loss": mkt_log_loss,
        "market_baseline_brier": mkt_brier,
        "by_track": by_track_metrics,
        "monthly_trend": monthly_trend,
    }

    feature_importances = _compute_permutation_importance(
        win_model_eval, X_val, meta_val["race_id"], y_win_val
    )

    # Refit final production models on 100% of historical data:
    # 1) Full model (with market odds) when live odds are available
    # 2) Fundamental model (no odds) for morning/pre-betting KRA racecards
    X_full = X_df.reset_index(drop=True)
    race_ids_full = meta_df["race_id"].reset_index(drop=True)
    y_win_full = meta_df["is_win"].reset_index(drop=True)
    y_top3_full = meta_df["is_top3"].reset_index(drop=True)

    win_model = RaceSoftmaxModel(feature_cols=FEATURE_COLUMNS).fit(X_full, race_ids_full, y_win_full)
    win_model.temperature_ = cal_t_full
    top3_model = LogisticTop3Model(feature_cols=FEATURE_COLUMNS).fit(X_full, y_top3_full)
    fundamental_win_model = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_full, race_ids_full, y_win_full
    )
    fundamental_win_model.temperature_ = max(cal_t_fund, 1.4)
    fundamental_top3_model = LogisticTop3Model(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_full, y_top3_full
    )

    # Train separately calibrated models for EACH track (Seoul=1, Jeju=2, Busan=3)
    def _fit_and_calibrate_track(m_id: int) -> dict[str, Any] | None:
        mask_all = meta_df["meet"] == m_id
        if int(meta_df.loc[mask_all, "race_id"].nunique()) < 15:
            return None
        # Track-specific validation temperature calibration when enough val races exist
        tr_m = train_mask & mask_all
        va_m = val_mask & mask_all
        t_full = cal_t_full
        t_fund = max(cal_t_fund, 1.4)
        if int(meta_df.loc[tr_m, "race_id"].nunique()) >= 10 and int(meta_df.loc[va_m, "race_id"].nunique()) >= 4:
            x_tr = X_df[tr_m].reset_index(drop=True)
            m_tr = meta_df[tr_m].reset_index(drop=True)
            x_va = X_df[va_m].reset_index(drop=True)
            m_va = meta_df[va_m].reset_index(drop=True)
            ev_full = RaceSoftmaxModel(feature_cols=FEATURE_COLUMNS).fit(x_tr, m_tr["race_id"], m_tr["is_win"])
            t_full = ev_full.calibrate_temperature(x_va, m_va["race_id"], m_va["is_win"].to_numpy(dtype=float))
            ev_fund = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(x_tr, m_tr["race_id"], m_tr["is_win"])
            t_fund = max(ev_fund.calibrate_temperature(x_va, m_va["race_id"], m_va["is_win"].to_numpy(dtype=float)), 1.3)

        xs = X_full[mask_all.to_numpy()].reset_index(drop=True)
        rs = race_ids_full[mask_all.to_numpy()].reset_index(drop=True)
        yw = y_win_full[mask_all.to_numpy()].reset_index(drop=True)
        yt = y_top3_full[mask_all.to_numpy()].reset_index(drop=True)
        wm = RaceSoftmaxModel(feature_cols=FEATURE_COLUMNS).fit(xs, rs, yw)
        wm.temperature_ = t_full
        tm = LogisticTop3Model(feature_cols=FEATURE_COLUMNS).fit(xs, yt)
        fwm = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(xs, rs, yw)
        fwm.temperature_ = t_fund
        ftm = LogisticTop3Model(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(xs, yt)
        return {
            "win": wm,
            "top3": tm,
            "fund_win": fwm,
            "fund_top3": ftm,
            "cal_t_full": t_full,
            "cal_t_fund": t_fund,
        }

    track_models: dict[int, dict[str, Any]] = {}
    for m_id in (1, 2, 3):
        tm_dict = _fit_and_calibrate_track(m_id)
        if tm_dict is not None:
            track_models[m_id] = tm_dict

    j_dict = track_models.get(2)
    j_wm = j_dict["win"] if j_dict else None
    j_tm = j_dict["top3"] if j_dict else None
    j_fwm = j_dict["fund_win"] if j_dict else None
    j_ftm = j_dict["fund_top3"] if j_dict else None

    tb_dict = track_models.get(1) or track_models.get(3)
    tb_wm = tb_dict["win"] if tb_dict else None
    tb_tm = tb_dict["top3"] if tb_dict else None
    tb_fwm = tb_dict["fund_win"] if tb_dict else None
    tb_ftm = tb_dict["fund_top3"] if tb_dict else None

    covered_meets = sorted({int(m) for m in meta_df["meet"].unique() if int(m) in TRACKS})
    tracks_covered = [f"{TRACKS[m]['name_en']} ({TRACKS[m]['name_ko']})" for m in covered_meets] or [
        "Seoul (서울)", "Busan-Gyeongnam (부경)", "Jeju (제주)"
    ]

    training_summary = {
        "data_source": data_source,
        "total_races": int(meta_df["race_id"].nunique()),
        "total_entries": int(len(meta_df)),
        "tracks_covered": tracks_covered,
        "per_track_models": sorted(list(track_models.keys())),
        "dedicated_jeju_model": 2 in track_models,
        "dedicated_thoroughbred_model": (1 in track_models) or (3 in track_models),
        "date_range": f"{unique_dates[0]} ~ {unique_dates[-1]}",
        "model_type": "Per-Track Calibrated Benter Softmax (Seoul / Busan / Jeju Separate Calibration)",
    }

    bundle = ModelBundle(
        win_model=win_model,
        top3_model=top3_model,
        fundamental_win_model=fundamental_win_model,
        fundamental_top3_model=fundamental_top3_model,
        tracker=full_tracker,
        metrics=metrics,
        feature_importances=feature_importances,
        training_summary=training_summary,
        track_models=track_models,
        jeju_win_model=j_wm,
        jeju_top3_model=j_tm,
        jeju_fund_win_model=j_fwm,
        jeju_fund_top3_model=j_ftm,
        tb_win_model=tb_wm,
        tb_top3_model=tb_tm,
        tb_fund_win_model=tb_fwm,
        tb_fund_top3_model=tb_ftm,
    )

    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)

    return bundle


def load_or_train_model() -> ModelBundle:
    if MODEL_PATH.exists():
        bundle: ModelBundle = joblib.load(MODEL_PATH)
        if (
            hasattr(bundle, "fundamental_win_model")
            and bundle.win_model.weights_ is not None
            and len(bundle.win_model.weights_) == len(FEATURE_COLUMNS)
        ):
            return bundle
    return train_model(save=True)


def _format_race_time(sec: float | None) -> str | None:
    if sec is None or sec <= 0:
        return None
    mins = int(sec // 60)
    rem = sec - mins * 60
    if mins > 0:
        return f"{mins}:{rem:04.1f}"
    return f"{rem:.1f}s"


def predict_race(bundle: ModelBundle, race_data: dict[str, Any]) -> dict[str, Any]:
    entries = race_data.get("entries", [])
    if not entries:
        raise ValueError("Race has no runner entries.")

    X_race, resolved_styles, pace_summary = build_race_feature_rows(entries, bundle.tracker)

    # Route to per-track separately calibrated model (Seoul / Jeju / Busan)
    meet_val = int(race_data.get("meet", 1))
    valid_odds = [
        float(e["win_odds"])
        for e in entries
        if e.get("win_odds") is not None and not pd.isna(e.get("win_odds")) and float(e["win_odds"]) > 1.0
    ]
    has_live_odds = len(set(valid_odds)) >= 2
    t_models = getattr(bundle, "track_models", None) or {}
    t_info = TRACKS.get(meet_val, TRACKS[1])

    # Always start from the Fundamental Model, then blend with live Market Odds via
    # Benter log-odds pooling whenever live odds are entered (ensures What-If / Quick Live Odds
    # always actively update Win %, Top-3 %, and Trifecta even when historical API lacked winOdds).
    if meet_val in t_models:
        tm_entry = t_models[meet_val]
        m_win = tm_entry["fund_win"]
        m_top3 = tm_entry["fund_top3"]
        model_used = f"Dedicated {t_info['name_en']} Model" + (" (+Live Odds Blend)" if has_live_odds else " (Fundamental)")
    else:
        m_win = bundle.fundamental_win_model
        m_top3 = bundle.fundamental_top3_model
        model_used = "Unified KRA Model" + (" (+Live Odds Blend)" if has_live_odds else " (Fundamental)")

    fund_win_probs = m_win.predict_race_probs(X_race)
    raw_top3 = m_top3.predict_probs(X_race)
    fund_top3_probs = _normalize_top3_probs(raw_top3, len(entries))

    if has_live_odds:
        # Build clean market-implied win distribution (missing individual odds fall back to fundamental prob)
        mkt_raw = np.array(
            [
                (1.0 / float(e["win_odds"]))
                if (e.get("win_odds") is not None and not pd.isna(e.get("win_odds")) and float(e["win_odds"]) > 1.0)
                else float(fund_win_probs[i])
                for i, e in enumerate(entries)
            ],
            dtype=float,
        )
        mkt_probs = mkt_raw / max(float(np.sum(mkt_raw)), 1e-9)

        # Benter log-odds blend: 45% Fundamental AI + 55% Live Market Odds
        alpha = 0.55
        log_blend = (1.0 - alpha) * np.log(np.clip(fund_win_probs, 1e-5, 1.0)) + alpha * np.log(
            np.clip(mkt_probs, 1e-5, 1.0)
        )
        log_blend -= np.max(log_blend)
        exp_blend = np.exp(log_blend)
        win_probs = exp_blend / np.sum(exp_blend)

        # Update Top-3 probabilities consistently with market-blended win strength
        mkt_top3_est = _normalize_top3_probs(np.power(mkt_probs, 0.65), len(entries))
        top3_probs = _normalize_top3_probs((1.0 - alpha) * fund_top3_probs + alpha * mkt_top3_est, len(entries))
    else:
        win_probs = fund_win_probs
        top3_probs = fund_top3_probs

    # When explicit 1C-4C corners are entered in What-If simulation, apply a clean bounded
    # corner-running adjustment (4C positioning + 3C->4C closing gain) so What-If corner edits
    # directly influence probabilities even if historical API lacked 1C-4C fields.
    has_explicit_corners = any(
        any(e.get(k) is not None and not pd.isna(e.get(k)) and float(e.get(k)) > 0 for k in ("ord1c", "ord2c", "ord3c", "ord4c"))
        for e in entries
    )
    if has_explicit_corners and race_data.get("source") == "custom":
        c4_pct = X_race["c4_pos_pct"].to_numpy(dtype=float)
        c_gain = np.clip(X_race["corner_move_3c_4c"].to_numpy(dtype=float), -5.0, 5.0)
        # Better 4C position (lower c4_pct) + positive 3C->4C closing gain boost log-odds modestly
        corner_delta = 0.55 * (0.5 - c4_pct) + 0.08 * c_gain
        adj_log = np.log(np.clip(win_probs, 1e-5, 1.0)) + corner_delta
        adj_log -= np.max(adj_log)
        adj_exp = np.exp(adj_log)
        win_probs = adj_exp / np.sum(adj_exp)

    top3_probs = np.maximum(top3_probs, np.minimum(win_probs * 1.15, 0.98))

    # Data completeness & uncertainty-adjusted EV threshold
    completeness_pct = float(pace_summary.get("completeness_pct", 100.0))
    missing_rate = max(0.0, 1.0 - completeness_pct / 100.0)
    ev_threshold = round(1.10 + 0.15 * missing_rate, 2)
    confidence_level = "high" if completeness_pct >= 65 else ("medium" if completeness_pct >= 35 else "low")

    predictions: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        wp = float(win_probs[idx])
        tp = float(top3_probs[idx])
        fair_odds = round(1.0 / max(wp, 1e-4), 2)
        market_odds = entry.get("win_odds")
        if market_odds is not None and float(market_odds) > 1.0:
            market_odds = float(market_odds)
            ev = round(wp * market_odds, 2)
            edge_pct = round((wp - (1.0 / market_odds)) * 100, 1)
            b = market_odds - 1.0
            kelly = max(0.0, (wp * b - (1.0 - wp)) / max(b, 1e-6)) * 0.25
            kelly_pct = round(min(kelly * 100, 10.0), 1)
        else:
            market_odds = None
            ev = None
            edge_pct = None
            kelly_pct = 0.0

        feat_row = X_race.iloc[idx]
        style = resolved_styles[idx]
        hr_key = str(entry.get("hr_name") or "").strip() or str(entry.get("hr_no") or "").strip()
        sire_resolved = str(entry.get("sire_name") or "").strip() or bundle.tracker.horse_sire.get(hr_key, "-")
        wg_hr_resolved = float(entry.get("wg_hr") or 0)
        if wg_hr_resolved <= 200 or wg_hr_resolved in (475.0, 310.0):
            wg_hr_resolved = bundle.tracker.horse_last_weight.get(hr_key, wg_hr_resolved or 480.0)
        sec = bundle.tracker.get_sectional_summary(entry)
        final_time_str = _format_race_time(sec["best_dist_time"] or sec["last_final_time"])
        display_fitness_list = pace_summary.get("display_fitness") or []
        disp_fit = display_fitness_list[idx] if idx < len(display_fitness_list) else 70.0
        predictions.append(
            {
                "chul_no": int(entry.get("chul_no") or (idx + 1)),
                "hr_no": str(entry.get("hr_no") or ""),
                "hr_name": str(entry.get("hr_name") or f"Horse #{idx + 1}"),
                "sire_name": sire_resolved,
                "running_style": style,
                "running_style_en": RUNNING_STYLE_EN.get(style, "Debut" if style == "신마" else style),
                "training_score": round(float(disp_fit), 1),
                "avg_s1f": sec["avg_s1f"],
                "avg_g3f": sec["avg_g3f"],
                "avg_g1f": sec["avg_g1f"],
                "last_corners": sec["last_corners"],
                "final_time": final_time_str,
                "avg_speed_mps": sec["avg_speed_mps"],
                "days_since_last_race": int(feat_row["days_since_last_race"]),
                "is_layoff_horse": bool(feat_row["is_layoff_horse"] >= 1.0),
                "age": int(entry.get("age") or 4),
                "sex": str(entry.get("sex") or "수"),
                "rating": int(entry.get("rating") or 50),
                "wg_budam": float(entry.get("wg_budam") or 54.0),
                "wg_hr": round(wg_hr_resolved, 1),
                "wg_diff": int(entry.get("wg_diff") or 0),
                "jk_name": str(entry.get("jk_name") or "-"),
                "tr_name": str(entry.get("tr_name") or "-"),
                "win_prob": wp,
                "win_pct": round(wp * 100, 1),
                "top3_prob": tp,
                "top3_pct": round(tp * 100, 1),
                "fair_odds": fair_odds,
                "win_odds": market_odds,
                "ev": ev,
                "edge_pct": edge_pct,
                "kelly_pct": kelly_pct,
                "is_value": bool(ev is not None and ev >= ev_threshold and wp >= 0.08),
                "hr_starts": int(feat_row["hr_starts"]),
                "hr_wins": int(entry.get("ord1_cnt_t") or 0),
                "hr_win_rate": round(float(feat_row["hr_win_rate"]) * 100, 1),
                "hr_top3_rate": round(float(feat_row["hr_top3_rate"]) * 100, 1),
                "sire_top3_rate": round(float(feat_row["sire_top3_rate"]) * 100, 1),
                "jk_win_rate": round(float(feat_row["jk_win_rate"]) * 100, 1),
                "tr_win_rate": round(float(feat_row["tr_win_rate"]) * 100, 1),
                "factors": _explain_runner(feat_row, style),
            }
        )

    predictions.sort(key=lambda r: r["win_prob"], reverse=True)
    for rank_i, p in enumerate(predictions, start=1):
        p["pred_rank"] = rank_i

    meet = int(race_data.get("meet", 1))
    track_info = TRACKS.get(meet, TRACKS[1])
    exotics = _harville_exotics(
        predictions,
        track_en=race_data.get("track_en", track_info["name_en"]),
        track_ko=race_data.get("track_ko", track_info["name_ko"]),
    )
    value_picks = [p for p in predictions if p["is_value"]]
    rc_dist = int(race_data.get("rc_dist", 1200))
    dist_ko, dist_en = get_distance_category(rc_dist)
    weather = str(race_data.get("weather", "맑음"))
    track_cond = str(race_data.get("track_cond", "양호"))

    return {
        "race": {
            "race_id": race_data.get("race_id", "custom"),
            "rc_date": race_data.get("rc_date", ""),
            "meet": meet,
            "track_en": race_data.get("track_en", track_info["name_en"]),
            "track_ko": race_data.get("track_ko", track_info["name_ko"]),
            "track_characteristics": track_info["characteristics"],
            "rc_no": race_data.get("rc_no", 1),
            "rc_dist": rc_dist,
            "dist_cat_ko": dist_ko,
            "dist_cat_en": dist_en,
            "grade": race_data.get("grade", ""),
            "weather": weather,
            "weather_en": WEATHER_EN.get(weather, weather),
            "track_cond": track_cond,
            "track_cond_en": TRACK_CONDITION_EN.get(track_cond, track_cond),
            "moisture_pct": int(race_data.get("moisture_pct", X_race["moisture_pct"].iloc[0])),
            "moisture_estimated": bool(race_data.get("moisture_estimated", False)),
            "pace_summary": pace_summary,
            "model_used": model_used,
            "completeness_pct": completeness_pct,
            "confidence_level": confidence_level,
            "ev_threshold": ev_threshold,
            "n_runners": len(predictions),
            "source": race_data.get("source", "demo"),
        },
        "predictions": predictions,
        "top_pick": predictions[0],
        "value_picks": value_picks[:3],
        "exotics": exotics,
    }
