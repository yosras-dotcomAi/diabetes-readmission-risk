"""Models and evaluation for 30-day readmission risk. All metrics are computed on a held-out test set."""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from prepare import CATEGORICAL, FEATURES, NUMERIC, TARGET

SEED = 42


# ---------------------------------------------------------------- splitting
def split_data(df: pd.DataFrame, seed: int = SEED) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """60/20/20 train/validation/test, stratified on the target. One row per patient, so no patient
    can appear in two parts."""
    train, rest = train_test_split(df, test_size=0.40, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest[TARGET], random_state=seed)
    return train, val, test


# ---------------------------------------------------------------- models
def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL),
    ])


def make_logistic(C: float) -> Pipeline:
    return Pipeline([("prep", _preprocessor()), ("clf", LogisticRegression(C=C, max_iter=3000))])


def make_boosting(seed: int = SEED) -> Pipeline:
    return Pipeline([("prep", _preprocessor()),
                     ("clf", HistGradientBoostingClassifier(
                         learning_rate=0.05, max_iter=400, max_depth=3, min_samples_leaf=60,
                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                         n_iter_no_change=20, random_state=seed))])


def fit_and_select(train: pd.DataFrame, val: pd.DataFrame, seed: int = SEED) -> Dict[str, object]:
    """Fit a logistic regression (C chosen on validation) and a boosting model, then pick the
    better one by validation average precision. The test set is not touched here."""
    X_tr, y_tr, X_va, y_va = train[FEATURES], train[TARGET], val[FEATURES], val[TARGET]
    best_lr, best_ap = None, -1.0
    grid = {}
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = make_logistic(C).fit(X_tr, y_tr)
        ap = average_precision_score(y_va, m.predict_proba(X_va)[:, 1])
        grid[C] = round(ap, 4)
        if ap > best_ap:
            best_lr, best_ap, best_C = m, ap, C
    gb = make_boosting(seed).fit(X_tr, y_tr)
    ap_gb = average_precision_score(y_va, gb.predict_proba(X_va)[:, 1])
    chosen = "boosting" if ap_gb > best_ap else "logistic"
    return {"logistic": best_lr, "boosting": gb, "chosen": chosen, "logistic_C": best_C,
            "val_ap": {"logistic": round(best_ap, 4), "boosting": round(ap_gb, 4)}, "lr_grid": grid}


class Calibrator:
    """Maps raw model scores to calibrated probabilities. method is "none", "platt" or "isotonic"."""

    def __init__(self, method: str):
        if method not in ("none", "platt", "isotonic"):
            raise ValueError(f"Unknown calibration method: {method!r}.")
        self.method = method
        self.model = None

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def fit(self, scores: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "platt":
            self.model = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(scores), y)
        elif self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(scores, y)
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if self.method == "platt":
            return self.model.predict_proba(self._logit(scores))[:, 1]
        if self.method == "isotonic":
            return self.model.predict(scores)
        return np.asarray(scores, dtype=float)


def select_calibrator(val_scores: np.ndarray, y_val: np.ndarray, seed: int = SEED, folds: int = 5
                      ) -> Tuple[Calibrator, Dict[str, float]]:
    """Choose no / Platt / isotonic calibration by cross-validated Brier score on the validation set
    only, then refit the winner on all of it. The test set plays no part in this choice."""
    from sklearn.model_selection import StratifiedKFold
    val_scores, y_val = np.asarray(val_scores, dtype=float), np.asarray(y_val)
    briers: Dict[str, float] = {}
    for method in ("none", "platt", "isotonic"):
        pooled = np.zeros(len(y_val))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(val_scores, y_val):
            pooled[te] = Calibrator(method).fit(val_scores[tr], y_val[tr]).predict(val_scores[te])
        briers[method] = float(brier_score_loss(y_val, pooled))
    best = min(briers, key=briers.get)
    return Calibrator(best).fit(val_scores, y_val), {k: round(v, 5) for k, v in briers.items()}


# ---------------------------------------------------------------- metrics
def bootstrap_ci(metric: Callable[[np.ndarray, np.ndarray], float], y: np.ndarray, p: np.ndarray,
                 n_boot: int = 500, seed: int = SEED, alpha: float = 0.05) -> Tuple[float, float, float]:
    """Point estimate and percentile bootstrap interval. Resamples that hold one class only are skipped."""
    rng = np.random.default_rng(seed)
    point = float(metric(y, p))
    vals: List[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(metric(y[idx], p[idx]))
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Observed rate against mean predicted risk in equal-count bins."""
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    out = d.groupby("bin").agg(n=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    return out.round(4)


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    """Logistic recalibration of the log-odds: slope near 1 and intercept near 0 mean good calibration."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(m.coef_[0][0]), float(m.intercept_[0])


def net_benefit(y: np.ndarray, p: np.ndarray, threshold: float) -> float:
    """Decision-curve net benefit when everyone with risk >= threshold is flagged."""
    n = len(y)
    flag = p >= threshold
    tp = float(np.sum(flag & (y == 1)))
    fp = float(np.sum(flag & (y == 0)))
    return tp / n - fp / n * threshold / (1 - threshold)


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: Iterable[float]) -> pd.DataFrame:
    prev = float(np.mean(y))
    rows = []
    for t in thresholds:
        rows.append({"threshold": round(float(t), 3), "model": net_benefit(y, p, t),
                     "treat_all": prev - (1 - prev) * t / (1 - t), "treat_none": 0.0})
    return pd.DataFrame(rows).round(5)


def flag_table(y: np.ndarray, p: np.ndarray, fractions: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.30)) -> pd.DataFrame:
    """What happens if the highest-risk share of discharges is flagged for follow-up."""
    n = len(y)
    prev = float(np.mean(y))
    order = np.argsort(-p, kind="stable")
    rows = []
    for f in fractions:
        k = int(round(f * n))
        flagged = order[:k]
        tp = float(y[flagged].sum())
        rows.append({"flagged_share": f, "risk_cutoff": float(p[flagged].min()),
                     "flagged_per_1000": round(1000 * f, 0),
                     "readmissions_caught_per_1000": round(1000 * tp / n, 1),
                     "precision": tp / k, "recall": tp / float(y.sum()), "lift": (tp / k) / prev})
    return pd.DataFrame(rows).round(4)


def group_metrics(df: pd.DataFrame, score_col: str, group_col: str, cutoff: float,
                  n_boot: int = 300, min_events: int = 30) -> pd.DataFrame:
    """Performance by group. Groups with fewer than `min_events` readmissions are reported without AUC."""
    rows = []
    for g, d in df.groupby(group_col):
        y, p = d[TARGET].to_numpy(), d[score_col].to_numpy()
        row = {"group_type": group_col, "group": g, "patients": len(d), "readmissions": int(y.sum()),
               "observed_rate": y.mean(), "mean_predicted": p.mean(),
               "flag_rate": float(np.mean(p >= cutoff)),
               "recall_at_cutoff": float(np.sum((p >= cutoff) & (y == 1)) / max(y.sum(), 1)),
               "roc_auc": np.nan, "auc_low": np.nan, "auc_high": np.nan}
        if y.sum() >= min_events and (len(y) - y.sum()) >= min_events:
            pt, lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=n_boot)
            row.update(roc_auc=pt, auc_low=lo, auc_high=hi)
        rows.append(row)
    return pd.DataFrame(rows).round(4)


def permutation_importance_table(model: Pipeline, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 5,
                                 seed: int = SEED) -> pd.DataFrame:
    """Drop in ROC-AUC when one input is shuffled, on the test set."""
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for col in FEATURES:
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            drops.append(base - roc_auc_score(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"feature": col, "auc_drop": float(np.mean(drops)), "auc_drop_sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).round(5).reset_index(drop=True)
