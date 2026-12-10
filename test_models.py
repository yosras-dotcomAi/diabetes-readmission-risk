import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from models import (Calibrator, bootstrap_ci, calibration_slope_intercept, calibration_table, decision_curve,
                    fit_and_select, flag_table, group_metrics, make_logistic, net_benefit,
                    permutation_importance_table, select_calibrator, split_data)
from prepare import FEATURES, NUMERIC, TARGET
from test_prepare import make_raw
from prepare import build_features, select_cohort


def synthetic(n=3000, seed=0, signal=True):
    """Real feature layout with random values and a planted signal in number_inpatient."""
    rng = np.random.default_rng(seed)
    rows = [{"encounter_id": i, "patient_nbr": i, "number_inpatient": int(rng.poisson(0.6)),
             "num_lab_procedures": int(rng.integers(1, 80)), "gender": rng.choice(["Male", "Female"]),
             "race": rng.choice(["Caucasian", "AfricanAmerican", "Asian"]),
             "age": rng.choice(["[40-50)", "[60-70)", "[70-80)", "[80-90)"])} for i in range(1, n + 1)]
    f = build_features(select_cohort(make_raw(rows)))
    logit = -2.6 + (0.9 * f["number_inpatient"] if signal else 0)
    f[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return f.reset_index(drop=True)


# ---------------------------------------------------------------- split
def test_split_is_60_20_20_disjoint_and_stratified():
    d = synthetic()
    tr, va, te = split_data(d)
    assert len(tr) + len(va) + len(te) == len(d)
    assert abs(len(tr) / len(d) - 0.6) < 0.01 and abs(len(va) / len(d) - 0.2) < 0.01
    assert set(tr.index).isdisjoint(va.index) and set(tr.index).isdisjoint(te.index) and set(va.index).isdisjoint(te.index)
    assert abs(tr[TARGET].mean() - te[TARGET].mean()) < 0.01


def test_split_is_reproducible():
    d = synthetic()
    a, b = split_data(d), split_data(d)
    assert all(x.index.equals(y.index) for x, y in zip(a, b))


# ---------------------------------------------------------------- bootstrap
def test_bootstrap_ci_contains_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 800); p = np.clip(y * 0.2 + rng.random(800) * 0.8, 0, 1)
    pt, lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=200)
    assert lo <= pt <= hi and 0.5 < pt < 1
    assert (pt, lo, hi) == bootstrap_ci(roc_auc_score, y, p, n_boot=200)


def test_bootstrap_interval_narrows_with_more_data():
    rng = np.random.default_rng(2)
    def width(n):
        y = rng.integers(0, 2, n); p = np.clip(y * 0.25 + rng.random(n) * 0.75, 0, 1)
        _, lo, hi = bootstrap_ci(roc_auc_score, y, p, n_boot=200)
        return hi - lo
    assert width(4000) < width(300)


# ---------------------------------------------------------------- calibration
def test_calibration_table_covers_every_patient():
    rng = np.random.default_rng(3)
    p = rng.random(1000); y = (rng.random(1000) < p).astype(int)
    t = calibration_table(y, p, bins=10)
    assert t["n"].sum() == 1000 and len(t) == 10
    assert t["mean_predicted"].is_monotonic_increasing


def test_calibration_slope_is_near_one_for_calibrated_scores():
    rng = np.random.default_rng(4)
    p = rng.beta(2, 12, 40000); y = (rng.random(40000) < p).astype(int)
    slope, intercept = calibration_slope_intercept(y, p)
    assert 0.9 < slope < 1.1 and abs(intercept) < 0.1


def test_calibration_slope_detects_overconfident_scores():
    rng = np.random.default_rng(5)
    true_p = rng.beta(2, 12, 40000); y = (rng.random(40000) < true_p).astype(int)
    logit = np.log(true_p / (1 - true_p)); over = 1 / (1 + np.exp(-2 * logit))  # exaggerated spread
    assert calibration_slope_intercept(y, over)[0] < 0.7


def test_calibrator_none_is_identity_and_others_are_valid_probabilities():
    rng = np.random.default_rng(6)
    s = rng.random(500); y = (rng.random(500) < s).astype(int)
    assert np.allclose(Calibrator("none").fit(s, y).predict(s), s)
    for m in ("platt", "isotonic"):
        out = Calibrator(m).fit(s, y).predict(s)
        assert ((out >= 0) & (out <= 1)).all()
        order = np.argsort(s)
        assert np.all(np.diff(out[order]) >= -1e-9)  # monotone in the score


def test_unknown_calibration_method_raises():
    with pytest.raises(ValueError):
        Calibrator("magic")


def test_select_calibrator_returns_a_known_method_with_scores_for_each():
    rng = np.random.default_rng(7)
    s = rng.beta(2, 12, 3000); y = (rng.random(3000) < s).astype(int)
    cal, briers = select_calibrator(s, y)
    assert cal.method in {"none", "platt", "isotonic"} and set(briers) == {"none", "platt", "isotonic"}
    assert briers[cal.method] == min(briers.values())


# ---------------------------------------------------------------- decision curve and flagging
def test_net_benefit_known_values():
    y = np.array([1, 1, 0, 0]); p = np.array([0.9, 0.4, 0.6, 0.1])
    assert net_benefit(y, p, 0.5) == pytest.approx(0.0)
    assert net_benefit(y, p, 0.3) == pytest.approx(0.5 - 0.25 * 0.3 / 0.7)


def test_decision_curve_treat_all_formula_and_treat_none_zero():
    y = np.array([1] * 20 + [0] * 80); p = np.linspace(0, 1, 100)
    dc = decision_curve(y, p, [0.1, 0.2])
    prev = 0.2
    assert dc["treat_all"].iloc[0] == pytest.approx(prev - (1 - prev) * 0.1 / 0.9, abs=1e-5)
    assert (dc["treat_none"] == 0).all()


def test_flag_table_with_a_perfect_score():
    y = np.array([1] * 10 + [0] * 90); p = np.where(y == 1, 0.9, 0.1)
    t = flag_table(y, p, fractions=(0.05, 0.10, 0.30)).set_index("flagged_share")
    assert t.loc[0.05, "precision"] == 1.0 and t.loc[0.10, "recall"] == 1.0
    assert t.loc[0.10, "lift"] == pytest.approx(10.0)
    assert t.loc[0.30, "readmissions_caught_per_1000"] == pytest.approx(100.0)
    assert t.loc[0.30, "precision"] == pytest.approx(10 / 30, abs=1e-4)


# ---------------------------------------------------------------- fairness table
def test_group_metrics_reports_auc_only_for_groups_with_enough_events():
    rng = np.random.default_rng(8)
    n_big, n_small = 600, 40
    y = np.r_[rng.integers(0, 2, n_big), [1, 1, 0, 0] * 10]
    p = np.clip(y * 0.3 + rng.random(len(y)) * 0.7, 0, 1)
    d = pd.DataFrame({TARGET: y, "risk": p, "grp": ["big"] * n_big + ["small"] * n_small})
    # make the small group too small to score: only 5 events
    d.loc[d.grp == "small", TARGET] = [1] * 5 + [0] * 35
    out = group_metrics(d, "risk", "grp", cutoff=0.6, n_boot=50, min_events=30).set_index("group")
    assert out.loc["big", "roc_auc"] > 0.5 and np.isnan(out.loc["small", "roc_auc"])
    assert out.loc["big", "patients"] == n_big and out.loc["small", "readmissions"] == 5
    assert 0 <= out.loc["big", "flag_rate"] <= 1


# ---------------------------------------------------------------- end to end on small data
def test_models_learn_a_planted_signal_and_selection_ignores_test_data():
    d = synthetic(n=3500)
    tr, va, te = split_data(d)
    fitted = fit_and_select(tr, va)
    assert fitted["chosen"] in {"logistic", "boosting"}
    p = fitted[fitted["chosen"]].predict_proba(te[FEATURES])[:, 1]
    assert roc_auc_score(te[TARGET], p) > 0.6
    assert set(fitted["val_ap"]) == {"logistic", "boosting"}


def test_logistic_pipeline_outputs_probabilities_and_ignores_unseen_categories():
    d = synthetic(n=1500)
    m = make_logistic(0.1).fit(d[FEATURES], d[TARGET])
    new = d[FEATURES].head(5).copy(); new["gender"] = "never_seen"
    out = m.predict_proba(new)[:, 1]
    assert ((out >= 0) & (out <= 1)).all()


def test_permutation_importance_ranks_signal_above_noise():
    d = synthetic(n=4000)
    tr, _, te = split_data(d)
    m = make_logistic(0.1).fit(tr[FEATURES], tr[TARGET])
    imp = permutation_importance_table(m, te[FEATURES], te[TARGET].to_numpy(), n_repeats=3).set_index("feature")
    assert imp.loc["number_inpatient", "auc_drop"] > 0.02
    assert imp.loc["number_inpatient", "auc_drop"] > imp.loc["num_lab_procedures", "auc_drop"]
