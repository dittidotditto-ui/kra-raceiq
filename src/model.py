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
        # Adaptive epoch count so 1,000-9,000 race datasets train in seconds without losing accuracy
        eff_epochs = self.epochs
        eff_lr = self.lr
        if n_races > 1200:
            eff_epochs = min(self.epochs, 85)
            eff_lr = max(self.lr, 0.06)
        elif n_races > 400:
            eff_epochs = min(self.epochs, 120)
            eff_lr = max(self.lr, 0.055)

        w = np.zeros(n_features, dtype=float)
        m = np.zeros(n_features, dtype=float)
        v = np.zeros(n_features, dtype=float)
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, eff_epochs + 1):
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
            w -= eff_lr * m_hat / (np.sqrt(v_hat) + eps)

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


class RaceMLPModel:
    """
    Pure-NumPy 1-hidden-layer non-linear neural ranker trained on race-level
    softmax cross-entropy with Adam + L2 regularization.
    Captures non-linear interactions (pace × moisture × gate × recent form)
    to ensemble with the linear Benter RaceSoftmaxModel.
    """

    def __init__(
        self,
        hidden_dim: int = 16,
        l2: float = 0.06,
        lr: float = 0.04,
        epochs: int = 80,
        feature_cols: list[str] | None = None,
        seed: int = 42,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.l2 = l2
        self.lr = lr
        self.epochs = epochs
        self.feature_cols = feature_cols or FEATURE_COLUMNS
        self.seed = seed
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.W1_: np.ndarray | None = None
        self.b1_: np.ndarray | None = None
        self.W2_: np.ndarray | None = None
        self.temperature_: float = 1.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self.mean_ = np.nanmean(X, axis=0)
            self.std_ = np.nanstd(X, axis=0)
            self.std_ = np.where(self.std_ < 1e-6, 1.0, self.std_)
        X_filled = np.where(np.isnan(X), self.mean_, X)
        return np.clip((X_filled - self.mean_) / self.std_, -6.0, 6.0)

    def _forward_scores(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.tanh(X @ self.W1_ + self.b1_)
        scores = h @ self.W2_
        return h, scores

    def fit(self, X_df: pd.DataFrame, race_ids: pd.Series, y_win: pd.Series) -> "RaceMLPModel":
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=True)
        y = y_win.to_numpy(dtype=float)

        race_groups: list[np.ndarray] = [
            grp.index.to_numpy()
            for _, grp in pd.Series(race_ids).reset_index(drop=True).groupby(
                race_ids.reset_index(drop=True), sort=False
            )
        ]
        n_features = X.shape[1]
        n_races = max(len(race_groups), 1)
        eff_epochs = self.epochs
        eff_lr = self.lr
        if n_races > 1200:
            eff_epochs = min(self.epochs, 35)
            eff_lr = max(self.lr, 0.05)
        elif n_races > 400:
            eff_epochs = min(self.epochs, 50)
            eff_lr = max(self.lr, 0.045)

        rng = np.random.default_rng(self.seed)

        self.W1_ = rng.normal(0.0, np.sqrt(1.0 / max(n_features, 1)), size=(n_features, self.hidden_dim))
        self.b1_ = np.zeros(self.hidden_dim, dtype=float)
        self.W2_ = rng.normal(0.0, np.sqrt(1.0 / max(self.hidden_dim, 1)), size=(self.hidden_dim,))

        params = [self.W1_, self.b1_, self.W2_]
        m_list = [np.zeros_like(p) for p in params]
        v_list = [np.zeros_like(p) for p in params]
        b1, b2, eps = 0.9, 0.999, 1e-8

        for t in range(1, eff_epochs + 1):
            h, scores = self._forward_scores(X)
            d_scores = np.zeros(len(X), dtype=float)
            for idxs in race_groups:
                s = scores[idxs] - np.max(scores[idxs])
                exp_s = np.exp(s)
                probs = exp_s / np.sum(exp_s)
                d_scores[idxs] = probs - y[idxs]

            g_W2 = (h.T @ d_scores) / n_races + self.l2 * self.W2_
            d_h = np.outer(d_scores, self.W2_) * (1.0 - h * h)
            g_W1 = (X.T @ d_h) / n_races + self.l2 * self.W1_
            g_b1 = np.sum(d_h, axis=0) / n_races

            grads = [g_W1, g_b1, g_W2]
            for i, (p, g) in enumerate(zip(params, grads)):
                m_list[i] = b1 * m_list[i] + (1.0 - b1) * g
                v_list[i] = b2 * v_list[i] + (1.0 - b2) * (g * g)
                m_hat = m_list[i] / (1.0 - b1**t)
                v_hat = v_list[i] / (1.0 - b2**t)
                p -= eff_lr * m_hat / (np.sqrt(v_hat) + eps)

        return self

    def calibrate_temperature(self, X_val: pd.DataFrame, race_ids_val: pd.Series, y_win_val: np.ndarray) -> float:
        X_raw = X_val[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        _, raw_scores = self._forward_scores(X)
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
        _, scores = self._forward_scores(X)
        scores = (scores / t) - np.max(scores / t)
        exp_s = np.exp(scores)
        return exp_s / np.sum(exp_s)

    def predict_grouped_probs(self, X_df: pd.DataFrame, race_ids: pd.Series) -> np.ndarray:
        X_raw = X_df[self.feature_cols].to_numpy(dtype=float)
        X = self._standardize(X_raw, fit=False)
        t = getattr(self, "temperature_", 1.0) or 1.0
        _, scores = self._forward_scores(X)
        scores = scores / t
        probs = np.zeros(len(X), dtype=float)
        for _, grp in pd.Series(race_ids).reset_index(drop=True).groupby(race_ids.reset_index(drop=True), sort=False):
            idxs = grp.index.to_numpy()
            s = scores[idxs] - np.max(scores[idxs])
            exp_s = np.exp(s)
            probs[idxs] = exp_s / np.sum(exp_s)
        return probs


def _blend_race_probs(p_linear: np.ndarray, p_mlp: np.ndarray, w_mlp: float = 0.35) -> np.ndarray:
    """Log-linear ensemble of Benter Softmax + Non-Linear MLP within a single race."""
    log_p = (1.0 - w_mlp) * np.log(np.clip(p_linear, 1e-6, 1.0)) + w_mlp * np.log(np.clip(p_mlp, 1e-6, 1.0))
    log_p -= np.max(log_p)
    exp_p = np.exp(log_p)
    return exp_p / np.sum(exp_p)


def _blend_grouped_probs(
    p_linear: np.ndarray, p_mlp: np.ndarray, race_ids: pd.Series, w_mlp: float = 0.35
) -> np.ndarray:
    probs = np.zeros(len(p_linear), dtype=float)
    for _, grp in pd.Series(race_ids).reset_index(drop=True).groupby(race_ids.reset_index(drop=True), sort=False):
        idxs = grp.index.to_numpy()
        probs[idxs] = _blend_race_probs(p_linear[idxs], p_mlp[idxs], w_mlp=w_mlp)
    return probs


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
    # Non-linear MLP ensemble members
    mlp_win_model: RaceMLPModel | None = None
    fundamental_mlp_win_model: RaceMLPModel | None = None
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
    exact_trifectas: list[dict[str, Any]] = []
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
                exact_trifectas.append(
                    {
                        "combo": f"{a['chul_no']} → {b['chul_no']} → {c['chul_no']}",
                        "horses": f"{a['hr_name']} → {b['hr_name']} → {c['hr_name']}",
                        "prob": round(p_abc * 100, 1),
                        "fair_odds": round(1.0 / max(p_abc, 1e-4), 1),
                    }
                )

    exact_trifectas.sort(key=lambda x: x["prob"], reverse=True)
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
        "exact_trifecta": exact_trifectas[:5],
    }


def _build_banker_tickets(runners: list[dict[str, Any]], anchor_no: int | None = None) -> dict[str, Any]:
    """
    Build '축마 잡고 3방' (Anchor/Banker 3-Way Tickets):
    - 단승 (Win): Anchor horse
    - 복승 3방 (Quinella 3-Way): Anchor + top 3 partners
    - 삼복승 3방 (Trio 3-Way, any order): Anchor + top 3 partner pairs
    - 삼쌍승 3방 (Exact Trifecta 3-Way, 1st->2nd->3rd): Anchor 1st -> top 3 ordered pairs
    """
    if not runners:
        return {}
    ordered = sorted(runners, key=lambda r: r["win_prob"], reverse=True)
    anchor = next((r for r in ordered if r["chul_no"] == anchor_no), ordered[0])
    others = [r for r in ordered if r["chul_no"] != anchor["chul_no"]]

    pa = anchor["win_prob"]
    da = max(1.0 - pa, 1e-6)

    # 복승 3방 (Quinella)
    q_list = []
    for b in others[:5]:
        pb = b["win_prob"]
        db = max(1.0 - pb, 1e-6)
        p_q = pa * (pb / da) + pb * (pa / db)
        q_list.append(
            {
                "combo": f"{anchor['chul_no']} - {b['chul_no']}",
                "horses": f"{anchor['hr_name']} / {b['hr_name']}",
                "prob": round(p_q * 100, 1),
                "fair_odds": round(1.0 / max(p_q, 1e-4), 1),
            }
        )
    q_list.sort(key=lambda x: x["prob"], reverse=True)

    # 삼복승 3방 (Trio, any order) & 삼쌍승 3방 (Exact Trifecta, Anchor 1st)
    trio_list = []
    exact_tri_list = []
    pool = others[:5]
    for i in range(len(pool)):
        b = pool[i]
        pb = b["win_prob"]
        db = max(1.0 - pb, 1e-6)
        for j in range(i + 1, len(pool)):
            c = pool[j]
            pc = c["win_prob"]
            dc = max(1.0 - pc, 1e-6)
            # 6 permutations for Trio (삼복승)
            perms = [
                (pa, pb, pc), (pa, pc, pb),
                (pb, pa, pc), (pb, pc, pa),
                (pc, pa, pb), (pc, pb, pa),
            ]
            p_trio = 0.0
            for x, y, z in perms:
                p_trio += x * (y / max(1.0 - x, 1e-6)) * (z / max(1.0 - x - y, 1e-6))
            trio_list.append(
                {
                    "combo": f"{anchor['chul_no']} - {b['chul_no']} - {c['chul_no']}",
                    "horses": f"{anchor['hr_name']} / {b['hr_name']} / {c['hr_name']}",
                    "prob": round(p_trio * 100, 1),
                    "fair_odds": round(1.0 / max(p_trio, 1e-4), 1),
                }
            )
            # Anchor 1st exact orders (A -> B -> C and A -> C -> B)
            p_abc = pa * (pb / da) * (pc / max(1.0 - pa - pb, 1e-6))
            p_acb = pa * (pc / da) * (pb / max(1.0 - pa - pc, 1e-6))
            exact_tri_list.append(
                {
                    "combo": f"{anchor['chul_no']} → {b['chul_no']} → {c['chul_no']}",
                    "horses": f"{anchor['hr_name']} → {b['hr_name']} → {c['hr_name']}",
                    "prob": round(p_abc * 100, 1),
                    "fair_odds": round(1.0 / max(p_abc, 1e-4), 1),
                }
            )
            exact_tri_list.append(
                {
                    "combo": f"{anchor['chul_no']} → {c['chul_no']} → {b['chul_no']}",
                    "horses": f"{anchor['hr_name']} → {c['hr_name']} → {b['hr_name']}",
                    "prob": round(p_acb * 100, 1),
                    "fair_odds": round(1.0 / max(p_acb, 1e-4), 1),
                }
            )

    trio_list.sort(key=lambda x: x["prob"], reverse=True)
    exact_tri_list.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "anchor": {
            "chul_no": anchor["chul_no"],
            "hr_name": anchor["hr_name"],
            "win_pct": anchor["win_pct"],
            "top3_pct": anchor["top3_pct"],
            "fair_odds": anchor["fair_odds"],
            "win_odds": anchor["win_odds"],
        },
        "win": [
            {
                "combo": f"#{anchor['chul_no']} {anchor['hr_name']}",
                "prob": anchor["win_pct"],
                "fair_odds": anchor["fair_odds"],
            }
        ],
        "quinella_3": q_list[:3],
        "trio_3": trio_list[:3],
        "exact_trifecta_3": exact_tri_list[:3],
    }


def _detect_dark_horses(
    predictions: list[dict[str, Any]],
    feat_by_no: dict[int, pd.Series],
    track_en: str,
    track_ko: str,
) -> list[dict[str, Any]]:
    """
    Identify high-upside Dark Horses / Longshots (복병마 — ranked #4+ with hidden upset signals)
    and generate clear EN & KO reasons explaining why they could pay out big.
    """
    candidates: list[dict[str, Any]] = []
    for p in predictions:
        rank = p.get("pred_rank", 99)
        if rank < 4 or rank > 9:
            continue
        if p["win_prob"] < 0.025:
            continue
        f = feat_by_no.get(p["chul_no"])
        if f is None:
            continue

        score = 0.0
        sig_en: list[str] = []
        sig_ko: list[str] = []

        if p["top3_pct"] >= 26.0:
            score += 2.2 + (p["top3_pct"] - 26.0) * 0.08
            sig_en.append(f"Hidden board threat ({p['top3_pct']}% Top-3 chance despite #{rank} rank)")
            sig_ko.append(f"모델 {rank}순위 대비 높은 입상 확률 (연승 {p['top3_pct']}%)")

        if float(f.get("pace_front_advantage", 0)) > 0:
            score += 2.5
            sig_en.append("Lone front-runner pace edge — can steal the race wire-to-wire")
            sig_ko.append("단독 선행 전개 이점 — 초반 주도권 장악 시 이변 가능")
        elif float(f.get("pace_closer_advantage", 0)) > 0:
            score += 2.3
            sig_en.append("Hot pace setup favors late closing kick down the stretch")
            sig_ko.append("하이페이스 전개로 직선 주로 막판 추입 탄력 극대화 기대")

        if float(f.get("jk_upgrade_delta", 0)) >= 0.03:
            delta_pct = round(float(f["jk_upgrade_delta"]) * 100, 1)
            score += 2.2
            sig_en.append(f"Key jockey upgrade to {p['jk_name']} (+{delta_pct}% win rate jump)")
            sig_ko.append(f"기수 업그레이드 ({p['jk_name']} 기승, 승률 +{delta_pct}%p 상승)")
        elif float(f.get("jk_recent30_win_rate", 0)) >= 0.14:
            r30 = round(float(f["jk_recent30_win_rate"]) * 100, 1)
            score += 1.6
            sig_en.append(f"Hot-streak jockey {p['jk_name']} ({r30}% win rate last 30d)")
            sig_ko.append(f"최근 30일 컨디션 최상 기수 {p['jk_name']} (승률 {r30}%)")

        if float(f.get("wg_budam_rel", 0)) <= -1.5:
            diff_kg = abs(round(float(f["wg_budam_rel"]), 1))
            score += 1.8
            sig_en.append(f"Light weight advantage ({p['wg_budam']}kg, -{diff_kg}kg vs field avg)")
            sig_ko.append(f"감량 이점 ({p['wg_budam']}kg, 출주마 평균 대비 -{diff_kg}kg 가벼움)")

        if float(f.get("moisture_front_interaction", 0)) > 0:
            score += 1.7
            sig_en.append(f"Wet-track front speed fit ({int(f['moisture_pct'])}% moisture)")
            sig_ko.append(f"포화/다습 주로({int(f['moisture_pct'])}%)에 강한 선행 스피드")
        elif float(f.get("track_pace_fit", 0)) > 0:
            score += 1.2
            sig_en.append(f"Running style ({p['running_style_en']}) suits {track_en} layout")
            sig_ko.append(f"{track_ko} 주로 특성에 잘 맞는 {p['running_style']} 각질")

        if float(f.get("corner_move_3c_4c", 0)) >= 1.5:
            score += 1.6
            sig_en.append(f"Strong 3C→4C corner acceleration (+{float(f['corner_move_3c_4c']):.1f} spots)")
            sig_ko.append(f"3C→4C 코너 추입 탄력 우수 (+{float(f['corner_move_3c_4c']):.1f}마신/순위 상승)")

        if float(f.get("hr_dist_cat_top3_rate", 0)) >= 0.40 and int(p.get("hr_starts", 0)) >= 2:
            score += 1.5
            sig_en.append("Proven distance-category aptitude")
            sig_ko.append("해당 거리대 입상 적성 검증")

        if p.get("ev") is not None and p["ev"] >= 1.05:
            score += 2.5 + (p["ev"] - 1.05) * 3.0
            sig_en.append(f"Positive market overlay (EV {p['ev']:.2f} at {p['win_odds']}x odds)")
            sig_ko.append(f"배당 메리트 포착 (기대값 EV {p['ev']:.2f}, 현재 배당 {p['win_odds']}배)")

        if not sig_en:
            sig_en.append(f"Undervalued mid-pack runner with {p['top3_pct']}% Top-3 upset upside")
            sig_ko.append(f"중하위 인기 대비 연승 확률 {p['top3_pct']}%로 복승·삼복승 고배당 축 가능")

        # Bonus for higher fair odds (bigger payout potential)
        score += min(p["fair_odds"] / 15.0, 2.0)

        candidates.append(
            {
                "chul_no": p["chul_no"],
                "hr_name": p["hr_name"],
                "jk_name": p["jk_name"],
                "running_style": p["running_style"],
                "running_style_en": p["running_style_en"],
                "pred_rank": rank,
                "win_pct": p["win_pct"],
                "top3_pct": p["top3_pct"],
                "fair_odds": p["fair_odds"],
                "win_odds": p["win_odds"],
                "ev": p["ev"],
                "upset_score": round(score, 1),
                "signals_en": sig_en[:3],
                "signals_ko": sig_ko[:3],
                "reason_en": " • ".join(sig_en[:3]),
                "reason_ko": " • ".join(sig_ko[:3]),
            }
        )

    candidates.sort(key=lambda x: x["upset_score"], reverse=True)
    return candidates[:2]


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
    # Cap validation sample to at most 180 recent races so 3-year datasets compute in <1s
    uniq_races = pd.Series(race_ids_val).unique()
    if len(uniq_races) > 180:
        keep_races = set(uniq_races[-180:])
        mask = pd.Series(race_ids_val).isin(keep_races).to_numpy()
        X_val = X_val.iloc[mask].reset_index(drop=True)
        race_ids_val = pd.Series(race_ids_val).iloc[mask].reset_index(drop=True)
        y_win_val = y_win_val[mask]

    base_probs = model.predict_grouped_probs(X_val, race_ids_val)
    base_loss = _binary_log_loss(y_win_val, base_probs)

    cols = list(model.feature_cols)
    deltas = []
    for col in cols:
        col_deltas = []
        for _ in range(2):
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
            for col, val in zip(cols, imp_arr)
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

    # Strict 3-way chronological split (zero future leakage, zero calibration leakage):
    # - First ~65% of unique dates -> Train
    # - Next  ~15% of unique dates -> Calibration (temperature scaling tuned ONLY here)
    # - Final ~20% of unique dates -> Untouched Holdout Test (never used for training or tuning)
    unique_dates = sorted(meta_df["rc_date"].unique())
    if len(unique_dates) >= 6:
        tr_end = max(2, int(len(unique_dates) * 0.65))
        cal_end = max(tr_end + 1, int(len(unique_dates) * 0.80))
        if cal_end >= len(unique_dates):
            cal_end = len(unique_dates) - 1
        train_dates = set(unique_dates[:tr_end])
        calib_dates = set(unique_dates[tr_end:cal_end])
        test_dates = set(unique_dates[cal_end:])
        train_mask = meta_df["rc_date"].isin(train_dates)
        calib_mask = meta_df["rc_date"].isin(calib_dates)
        val_mask = meta_df["rc_date"].isin(test_dates)
    elif len(unique_dates) >= 2:
        split_idx = max(1, int(len(unique_dates) * 0.80))
        if split_idx >= len(unique_dates):
            split_idx = len(unique_dates) - 1
        train_dates = set(unique_dates[:split_idx])
        train_mask = meta_df["rc_date"].isin(train_dates)
        val_mask = ~train_mask
        calib_mask = val_mask
    else:
        unique_races = list(meta_df["race_id"].unique())
        split_idx = max(1, int(len(unique_races) * 0.80))
        if split_idx >= len(unique_races):
            split_idx = max(1, len(unique_races) - 1)
        train_races = set(unique_races[:split_idx])
        train_mask = meta_df["race_id"].isin(train_races)
        val_mask = ~train_mask
        calib_mask = val_mask

    X_train = X_df[train_mask].reset_index(drop=True)
    X_calib = X_df[calib_mask].reset_index(drop=True)
    X_val = X_df[val_mask].reset_index(drop=True)
    meta_train = meta_df[train_mask].reset_index(drop=True)
    meta_calib = meta_df[calib_mask].reset_index(drop=True)
    meta_val = meta_df[val_mask].reset_index(drop=True)

    # Calibrate temperatures strictly on X_calib (NEVER on the untouched holdout X_val!)
    win_model_eval = RaceSoftmaxModel().fit(X_train, meta_train["race_id"], meta_train["is_win"])
    cal_t_full = win_model_eval.calibrate_temperature(X_calib, meta_calib["race_id"], meta_calib["is_win"].to_numpy(dtype=float))
    mlp_eval = RaceMLPModel().fit(X_train, meta_train["race_id"], meta_train["is_win"])
    cal_t_mlp = mlp_eval.calibrate_temperature(X_calib, meta_calib["race_id"], meta_calib["is_win"].to_numpy(dtype=float))
    fund_eval = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_train, meta_train["race_id"], meta_train["is_win"]
    )
    cal_t_fund = fund_eval.calibrate_temperature(X_calib, meta_calib["race_id"], meta_calib["is_win"].to_numpy(dtype=float))
    fund_mlp_eval = RaceMLPModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_train, meta_train["race_id"], meta_train["is_win"]
    )
    cal_t_fund_mlp = fund_mlp_eval.calibrate_temperature(X_calib, meta_calib["race_id"], meta_calib["is_win"].to_numpy(dtype=float))
    fund_top3_eval = LogisticTop3Model(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(X_train, meta_train["is_top3"])

    # PRIMARY EVALUATION: Pre-Race Only (NO final closing odds!) on Untouched Holdout X_val
    val_fund_lin = fund_eval.predict_grouped_probs(X_val, meta_val["race_id"])
    val_fund_mlp = fund_mlp_eval.predict_grouped_probs(X_val, meta_val["race_id"])
    val_win_probs = _blend_grouped_probs(val_fund_lin, val_fund_mlp, meta_val["race_id"], w_mlp=0.35)
    val_top3_probs = fund_top3_eval.predict_probs(X_val)

    # COMPARISON: With Closing Odds model on same untouched holdout (to measure closing-odds lift)
    val_odds_lin = win_model_eval.predict_grouped_probs(X_val, meta_val["race_id"])
    val_odds_mlp = mlp_eval.predict_grouped_probs(X_val, meta_val["race_id"])
    val_with_odds_probs = _blend_grouped_probs(val_odds_lin, val_odds_mlp, meta_val["race_id"], w_mlp=0.35)

    # OVERFITTING CHECK: Train accuracy vs Untouched Holdout accuracy (Pre-Race Only)
    tr_fund_lin = fund_eval.predict_grouped_probs(X_train, meta_train["race_id"])
    tr_fund_mlp = fund_mlp_eval.predict_grouped_probs(X_train, meta_train["race_id"])
    tr_win_probs = _blend_grouped_probs(tr_fund_lin, tr_fund_mlp, meta_train["race_id"], w_mlp=0.35)
    meta_train_tmp = meta_train[["race_id", "ord"]].copy()
    meta_train_tmp["p"] = tr_win_probs
    tr_hits = sum(
        1 for _, g in meta_train_tmp.groupby("race_id", sort=False) if int(meta_train_tmp.loc[g["p"].idxmax(), "ord"]) == 1
    )
    n_tr_races = max(int(meta_train["race_id"].nunique()), 1)
    train_win_accuracy = round(tr_hits / n_tr_races * 100, 1)

    meta_val["pred_win"] = val_win_probs
    meta_val["pred_top3"] = val_top3_probs
    meta_val["pred_win_odds"] = val_with_odds_probs

    top1_hits = 0
    top1_in_top3 = 0
    top3_overlap_sum = 0.0
    n_val_races = 0
    total_staked = 0.0
    total_returned = 0.0
    kelly_staked = 0.0
    kelly_returned = 0.0
    val_only_staked = 0.0
    val_only_returned = 0.0
    winning_odds_list: list[float] = []

    by_track_acc: dict[int, dict[str, Any]] = {}
    by_dist_acc: dict[str, dict[str, Any]] = {}
    by_field_acc: dict[str, dict[str, Any]] = {}
    by_month_acc: dict[str, dict[str, Any]] = {}

    for _, grp in meta_val.groupby("race_id", sort=False):
        pick_idx = grp["pred_win"].idxmax()
        actual_ord = int(meta_val.loc[pick_idx, "ord"])
        meet_i = int(grp["meet"].iloc[0])
        rc_dist_i = int(grp["rc_dist"].iloc[0]) if "rc_dist" in grp.columns else 1200
        dist_ko, _ = get_distance_category(rc_dist_i)
        n_run_i = int(grp["n_runners"].iloc[0]) if "n_runners" in grp.columns else len(grp)
        field_bucket = "small" if n_run_i <= 9 else "large"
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

        # Evaluate Value-Only (EV >= 1.10) and Quarter-Kelly across all runners in race
        for r_idx, r_row in grp.iterrows():
            ro = r_row["win_odds"]
            if ro is not None and not pd.isna(ro) and float(ro) > 1.0:
                ro_f = float(ro)
                wp_r = float(r_row["pred_win"])
                ev_r = wp_r * ro_f
                won_r = int(r_row["ord"]) == 1
                if ev_r >= 1.10 and wp_r >= 0.08:
                    val_only_staked += 1.0
                    if won_r:
                        val_only_returned += ro_f
                b_r = ro_f - 1.0
                k_frac = max(0.0, (wp_r * b_r - (1.0 - wp_r)) / max(b_r, 1e-6)) * 0.25
                k_stake = min(k_frac, 0.10)
                if k_stake > 0.005:
                    kelly_staked += k_stake
                    if won_r:
                        kelly_returned += k_stake * ro_f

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

        # Per-distance accumulation
        bd = by_dist_acc.setdefault(dist_ko, {"races": 0, "wins": 0, "places": 0, "y": [], "p": []})
        bd["races"] += 1
        bd["wins"] += is_hit
        bd["places"] += is_place
        bd["y"].extend(grp["is_win"].to_list())
        bd["p"].extend(grp["pred_win"].to_list())

        # Per-field-size accumulation
        bf = by_field_acc.setdefault(field_bucket, {"races": 0, "wins": 0, "places": 0, "y": [], "p": []})
        bf["races"] += 1
        bf["wins"] += is_hit
        bf["places"] += is_place
        bf["y"].extend(grp["is_win"].to_list())
        bf["p"].extend(grp["pred_win"].to_list())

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

    dist_en_map = {"단거리": "Sprint (≤1200m)", "중거리": "Middle (1300-1600m)", "장거리": "Long (≥1700m)"}
    by_distance_metrics = []
    for dk in ("단거리", "중거리", "장거리"):
        if dk not in by_dist_acc:
            continue
        d = by_dist_acc[dk]
        y_arr = np.array(d["y"], dtype=float)
        p_arr = np.array(d["p"], dtype=float)
        by_distance_metrics.append(
            {
                "category_ko": dk,
                "category_en": dist_en_map.get(dk, dk),
                "races": d["races"],
                "win_pct": round(d["wins"] / max(d["races"], 1) * 100, 1),
                "place_pct": round(d["places"] / max(d["races"], 1) * 100, 1),
                "brier": round(_brier_score(y_arr, p_arr), 4),
                "log_loss": round(_binary_log_loss(y_arr, p_arr), 4),
            }
        )

    field_labels = {
        "small": ("Small Field (≤9)", "소편성 (9두 이하)"),
        "large": ("Large Field (10+)", "대편성 (10두 이상)"),
    }
    by_field_metrics = []
    for fk in ("small", "large"):
        if fk not in by_field_acc:
            continue
        d = by_field_acc[fk]
        y_arr = np.array(d["y"], dtype=float)
        p_arr = np.array(d["p"], dtype=float)
        by_field_metrics.append(
            {
                "bucket": fk,
                "label_en": field_labels[fk][0],
                "label_ko": field_labels[fk][1],
                "races": d["races"],
                "win_pct": round(d["wins"] / max(d["races"], 1) * 100, 1),
                "place_pct": round(d["places"] / max(d["races"], 1) * 100, 1),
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
    kelly_roi = round(((kelly_returned - kelly_staked) / kelly_staked) * 100, 1) if kelly_staked > 0 else None
    value_only_roi = round(((val_only_returned - val_only_staked) / val_only_staked) * 100, 1) if val_only_staked > 0 else None
    avg_win_odds = round(float(np.mean(winning_odds_list)), 2) if winning_odds_list else None

    # With-Closing-Odds comparison on same untouched holdout
    wo_hits = 0
    wo_places = 0
    for _, grp in meta_val.groupby("race_id", sort=False):
        ord_wo = int(meta_val.loc[grp["pred_win_odds"].idxmax(), "ord"])
        if ord_wo == 1:
            wo_hits += 1
        if ord_wo <= 3:
            wo_places += 1
    with_odds_win_acc = round(wo_hits / max(n_val_races, 1) * 100, 1)
    with_odds_place_acc = round(wo_places / max(n_val_races, 1) * 100, 1)
    with_odds_ll = round(_binary_log_loss(y_win_val, val_with_odds_probs), 4)

    pre_race_win_acc = round(top1_hits / max(n_val_races, 1) * 100, 1)
    holdout_dates = sorted(meta_val["rc_date"].unique())
    holdout_range = f"{holdout_dates[0]} ~ {holdout_dates[-1]}" if holdout_dates else ""

    metrics = {
        "eval_type": "Strict 3-way time split (65% Train / 15% Calib / 20% Untouched Holdout — Pre-Race Only, No Closing Odds)",
        "holdout_date_range": holdout_range,
        "val_races": n_val_races,
        "top1_win_accuracy": pre_race_win_acc,
        "top1_place_accuracy": round(top1_in_top3 / max(n_val_races, 1) * 100, 1),
        "top3_precision": round(top3_overlap_sum / max(n_val_races, 1) * 100, 1),
        "win_brier_score": round(_brier_score(y_win_val, val_win_probs), 4),
        "win_log_loss": round(_binary_log_loss(y_win_val, val_win_probs), 4),
        "top3_brier_score": round(_brier_score(y_top3_val, val_top3_probs), 4),
        "train_win_accuracy": train_win_accuracy,
        "overfit_gap_pct": round(train_win_accuracy - pre_race_win_acc, 1),
        "with_odds_win_accuracy": with_odds_win_acc,
        "with_odds_place_accuracy": with_odds_place_acc,
        "with_odds_log_loss": with_odds_ll,
        "odds_lift_pct": round(with_odds_win_acc - pre_race_win_acc, 1),
        "point_in_time_guard": True,
        "scratched_filtered": True,
        "flat_bet_roi_pct": roi_overall,
        "kelly_roi_pct": kelly_roi,
        "value_only_roi_pct": value_only_roi,
        "value_only_bets": int(val_only_staked),
        "avg_winning_odds": avg_win_odds,
        "market_baseline_win_pct": mkt_win_pct,
        "market_baseline_log_loss": mkt_log_loss,
        "market_baseline_brier": mkt_brier,
        "by_track": by_track_metrics,
        "by_distance": by_distance_metrics,
        "by_field_size": by_field_metrics,
        "monthly_trend": monthly_trend,
    }

    feature_importances = _compute_permutation_importance(
        fund_eval, X_val, meta_val["race_id"], y_win_val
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
    mlp_win_model = RaceMLPModel(feature_cols=FEATURE_COLUMNS).fit(X_full, race_ids_full, y_win_full)
    mlp_win_model.temperature_ = max(cal_t_mlp, 1.2)
    top3_model = LogisticTop3Model(feature_cols=FEATURE_COLUMNS).fit(X_full, y_top3_full)
    fundamental_win_model = RaceSoftmaxModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_full, race_ids_full, y_win_full
    )
    fundamental_win_model.temperature_ = max(cal_t_fund, 1.4)
    fundamental_mlp_win_model = RaceMLPModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(
        X_full, race_ids_full, y_win_full
    )
    fundamental_mlp_win_model.temperature_ = max(cal_t_fund_mlp, 1.4)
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
        fmlp = RaceMLPModel(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(xs, rs, yw)
        fmlp.temperature_ = max(t_fund, 1.4)
        ftm = LogisticTop3Model(feature_cols=FUNDAMENTAL_FEATURE_COLUMNS).fit(xs, yt)
        return {
            "win": wm,
            "top3": tm,
            "fund_win": fwm,
            "fund_mlp": fmlp,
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
        "model_type": "Per-Track Calibrated Ensemble (65% Benter Softmax + 35% Non-Linear MLP)",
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
        mlp_win_model=mlp_win_model,
        fundamental_mlp_win_model=fundamental_mlp_win_model,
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
        m_mlp = tm_entry.get("fund_mlp")
        m_top3 = tm_entry["fund_top3"]
        model_used = f"Dedicated {t_info['name_en']} Ensemble" + (" (+Live Odds)" if has_live_odds else " (Softmax+MLP)")
    else:
        m_win = bundle.fundamental_win_model
        m_mlp = getattr(bundle, "fundamental_mlp_win_model", None)
        m_top3 = bundle.fundamental_top3_model
        model_used = "Unified KRA Ensemble" + (" (+Live Odds)" if has_live_odds else " (Softmax+MLP)")

    lin_win_probs = m_win.predict_race_probs(X_race)
    if m_mlp is not None:
        mlp_win_probs = m_mlp.predict_race_probs(X_race)
        fund_win_probs = _blend_race_probs(lin_win_probs, mlp_win_probs, w_mlp=0.35)
    else:
        fund_win_probs = lin_win_probs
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

    # Pre-compute projected 1C-4C fallback positions for races where KRA API omitted corner splits
    n_run = len(entries)
    style_early_rank = {"선행": 0.0, "선입": 1.0, "신마": 1.5, "추입": 2.2}
    early_order = sorted(
        range(n_run),
        key=lambda i: (
            style_early_rank.get(resolved_styles[i], 1.5),
            float(X_race.iloc[i]["chul_no"]) * 0.15,
            float(X_race.iloc[i]["hr_recent3_avg_ord"]) * 0.2,
        ),
    )
    late_order = sorted(
        range(n_run),
        key=lambda i: (
            -float(win_probs[i]),
            float(X_race.iloc[i]["hr_recent3_avg_ord"]),
        ),
    )
    early_pos_map = {idx_i: pos for pos, idx_i in enumerate(early_order, start=1)}
    late_pos_map = {idx_i: pos for pos, idx_i in enumerate(late_order, start=1)}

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

        # Resolve 1C-4C corners: 1) Explicit What-If input, 2) Historical API corners, 3) Projected pace corners
        def _clean_c(v: Any) -> int | None:
            if v is not None and not pd.isna(v) and int(float(v)) > 0:
                return int(float(v))
            return None

        e_c1, e_c2, e_c3, e_c4 = (
            _clean_c(entry.get("ord1c")),
            _clean_c(entry.get("ord2c")),
            _clean_c(entry.get("ord3c")),
            _clean_c(entry.get("ord4c")),
        )
        if any(x is not None for x in (e_c1, e_c2, e_c3, e_c4)):
            res_c1, res_c2, res_c3, res_c4 = e_c1, e_c2, e_c3, e_c4
            corners_str = f"{res_c1 or '-'}-{res_c2 or '-'}-{res_c3 or '-'}-{res_c4 or '-'}"
            corners_est = False
        elif sec["last_corners"]:
            parts = sec["last_corners"].split("-")
            res_c1 = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else None
            res_c2 = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            res_c3 = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None
            res_c4 = int(parts[3]) if len(parts) > 3 and parts[3].isdigit() else None
            corners_str = sec["last_corners"]
            corners_est = False
        else:
            ep = early_pos_map[idx]
            lp = late_pos_map[idx]
            res_c1 = ep
            res_c2 = max(1, min(n_run, int(round(ep * 0.8 + lp * 0.2))))
            res_c3 = max(1, min(n_run, int(round(ep * 0.5 + lp * 0.5))))
            res_c4 = max(1, min(n_run, int(round(ep * 0.25 + lp * 0.75))))
            corners_str = f"{res_c1}-{res_c2}-{res_c3}-{res_c4}"
            corners_est = True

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
                "ord1c": res_c1,
                "ord2c": res_c2,
                "ord3c": res_c3,
                "ord4c": res_c4,
                "last_corners": corners_str,
                "corners_estimated": corners_est,
                "final_time": final_time_str,
                "avg_speed_mps": sec["avg_speed_mps"],
                "recent_finishes": sec.get("recent_finishes"),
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
    t_en = race_data.get("track_en", track_info["name_en"])
    t_ko = race_data.get("track_ko", track_info["name_ko"])
    exotics = _harville_exotics(
        predictions,
        track_en=t_en,
        track_ko=t_ko,
    )
    banker_tickets = _build_banker_tickets(predictions)
    feat_by_no = {int(entries[i].get("chul_no") or (i + 1)): X_race.iloc[i] for i in range(len(entries))}
    dark_horses = _detect_dark_horses(predictions, feat_by_no, t_en, t_ko)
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
            "track_en": t_en,
            "track_ko": t_ko,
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
        "banker_tickets": banker_tickets,
        "dark_horses": dark_horses,
    }
