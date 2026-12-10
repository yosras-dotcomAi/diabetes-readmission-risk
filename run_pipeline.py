"""Run the whole analysis and write results/ and charts/.

Usage:  python run_pipeline.py data/diabetic_data.csv
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score, roc_curve

from models import (SEED, bootstrap_ci, calibration_slope_intercept, calibration_table, decision_curve,
                    fit_and_select, flag_table, group_metrics, select_calibrator,
                    permutation_importance_table, split_data)
from prepare import FEATURES, GROUP_COLUMNS, TARGET, build_features, select_cohort

TEAL, AMBER, GREY, RED = "#2a9d8f", "#e9a23b", "#8d99ae", "#d1495b"


def main(path: str) -> None:
    for folder in ("results", "charts"):
        os.makedirs(folder, exist_ok=True)

    raw = pd.read_csv(path, na_values=["?"], low_memory=False)
    cohort = select_cohort(raw)
    data = build_features(cohort)
    train, val, test = split_data(data)
    assert set(train.index).isdisjoint(val.index) and set(train.index).isdisjoint(test.index) \
        and set(val.index).isdisjoint(test.index), "splits overlap"
    summary = {
        "raw_encounters": int(len(raw)), "raw_patients": int(raw["patient_nbr"].nunique()),
        "cohort_patients": int(len(data)), "readmitted_30d": int(data[TARGET].sum()),
        "readmit_rate_pct": round(100 * data[TARGET].mean(), 2),
        "train": int(len(train)), "validation": int(len(val)), "test": int(len(test)),
        "test_readmitted": int(test[TARGET].sum()), "seed": SEED, "n_features": len(FEATURES),
    }

    # ---- fit on train, choose on validation (the test set is not used for any choice)
    fitted = fit_and_select(train, val)
    chosen = fitted["chosen"]
    y_val, y_te = val[TARGET].to_numpy(), test[TARGET].to_numpy()
    scores = {
        "logistic": (fitted["logistic"].predict_proba(val[FEATURES])[:, 1], fitted["logistic"].predict_proba(test[FEATURES])[:, 1]),
        "boosting": (fitted["boosting"].predict_proba(val[FEATURES])[:, 1], fitted["boosting"].predict_proba(test[FEATURES])[:, 1]),
    }
    cal, cal_briers = select_calibrator(scores[chosen][0], y_val)
    p_val_cal, p_te_cal = cal.predict(scores[chosen][0]), cal.predict(scores[chosen][1])

    # ---- test metrics with bootstrap intervals
    rule = test["number_inpatient"].to_numpy().astype(float)  # simple rule: prior-year inpatient stays
    rows = []
    def add(name, p, prob=True):
        auc = bootstrap_ci(roc_auc_score, y_te, p)
        ap = bootstrap_ci(average_precision_score, y_te, p)
        row = {"model": name, "roc_auc": auc[0], "roc_auc_low": auc[1], "roc_auc_high": auc[2],
               "pr_auc": ap[0], "pr_auc_low": ap[1], "pr_auc_high": ap[2]}
        if prob:
            b = bootstrap_ci(brier_score_loss, y_te, p)
            row.update(brier=b[0], brier_low=b[1], brier_high=b[2])
        rows.append(row)
    add("Rule: prior-year inpatient stays", rule, prob=False)
    add("Logistic regression", scores["logistic"][1])
    add("Gradient boosting", scores["boosting"][1])
    add(f"Chosen model ({chosen}), calibration: {cal.method}", p_te_cal)
    metrics = pd.DataFrame(rows).round(4)
    metrics["prevalence_test"] = round(float(y_te.mean()), 4)
    metrics.to_csv("results/metrics.csv", index=False)

    # ---- calibration, decision curve, flag table
    cal_before = calibration_table(y_te, scores[chosen][1]); cal_after = calibration_table(y_te, p_te_cal)
    cal_before["version"], cal_after["version"] = "raw scores", f"after {cal.method} calibration"
    pd.concat([cal_before, cal_after]).to_csv("results/calibration.csv", index=False)
    s0, i0 = calibration_slope_intercept(y_te, scores[chosen][1]); s1, i1 = calibration_slope_intercept(y_te, p_te_cal)
    dc = decision_curve(y_te, p_te_cal, np.arange(0.02, 0.301, 0.01)); dc.to_csv("results/decision_curve.csv", index=False)
    flags = flag_table(y_te, p_te_cal); flags.to_csv("results/flag_table.csv", index=False)

    # ---- fairness: a cut-off fixed on the validation set (top 10% flagged), applied to the test set
    cutoff = float(np.quantile(p_val_cal, 0.90))
    te = test.reset_index(drop=True).assign(risk=p_te_cal)
    groups = pd.concat([group_metrics(te, "risk", g, cutoff) for g in GROUP_COLUMNS])
    groups["group_type"] = groups["group_type"].map({"age_group": "Age", "gender_report": "Gender", "race_report": "Race"})
    groups.to_csv("results/group_metrics.csv", index=False)

    # ---- importance for the chosen model
    imp = permutation_importance_table(fitted[chosen], test[FEATURES], y_te); imp.to_csv("results/importance.csv", index=False)

    # ---- predictions file used by the dashboard (no identifiers)
    out = te[["risk", TARGET, "number_inpatient"] + GROUP_COLUMNS].rename(columns={"risk": "risk_score"})
    out["risk_score"] = out["risk_score"].round(5)
    out.to_csv("results/test_predictions.csv", index=False)

    card = {**summary, "chosen_model": chosen, "logistic_C": fitted["logistic_C"], "validation_average_precision": fitted["val_ap"],
            "calibration_method": cal.method, "calibration_cv_brier_on_validation": cal_briers, "calibration_slope_before": round(s0, 3), "calibration_intercept_before": round(i0, 3),
            "calibration_slope_after": round(s1, 3), "calibration_intercept_after": round(i1, 3),
            "validation_top10pct_cutoff": round(cutoff, 4)}
    json.dump(card, open("results/model_card.json", "w"), indent=2)

    # ---- charts
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for name, p, c in [("Rule: prior inpatient stays", rule, GREY), ("Logistic regression", scores["logistic"][1], AMBER),
                       ("Gradient boosting", scores["boosting"][1], RED), (f"Chosen model ({chosen})", p_te_cal, TEAL)]:
        f, t, _ = roc_curve(y_te, p); ax[0].plot(f, t, color=c, label=f"{name} ({roc_auc_score(y_te, p):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, p); ax[1].plot(rc, pr, color=c, label=f"{name} ({average_precision_score(y_te, p):.3f})")
    ax[0].plot([0, 1], [0, 1], ":", color="k", lw=0.8); ax[0].set(title="ROC curve (AUC in brackets)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y_te.mean(), ls=":", color="k", lw=0.8); ax[1].set(title="Precision-recall (average precision in brackets)", xlabel="Recall", ylabel="Precision")
    for a in ax: a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("charts/roc_pr.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for d, c, lab in [(cal_before, AMBER, "raw scores"), (cal_after, TEAL, f"after {cal.method} calibration")]:
        ax.plot(d["mean_predicted"], d["observed"], "o-", color=c, label=lab)
    top = max(cal_before.observed.max(), cal_before.mean_predicted.max(), cal_after.observed.max()) * 1.1
    ax.plot([0, top], [0, top], ":", color="k", lw=0.8); ax.set(title="Calibration on the test set", xlabel="Mean predicted risk", ylabel="Observed readmission rate")
    ax.legend(); fig.tight_layout(); fig.savefig("charts/calibration.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.4))
    ax.plot(dc.threshold, dc.model, color=TEAL, label="Model"); ax.plot(dc.threshold, dc.treat_all, color=GREY, label="Flag everyone")
    ax.axhline(0, color="k", lw=0.8, label="Flag no one"); ax.set(title="Decision curve (net benefit)", xlabel="Risk threshold", ylabel="Net benefit", ylim=(-0.01, max(dc.model.max(), 0.02) * 1.3))
    ax.legend(); fig.tight_layout(); fig.savefig("charts/decision_curve.png", dpi=150); plt.close(fig)

    g = groups[groups.roc_auc.notna()].copy(); g["label"] = g.group_type + ": " + g.group
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(g) + 1.4))
    ax.errorbar(g.roc_auc, range(len(g)), xerr=[g.roc_auc - g.auc_low, g.auc_high - g.roc_auc], fmt="o", color=TEAL, ecolor=GREY, capsize=3)
    ax.axvline(float(metrics.iloc[3]["roc_auc"]), ls=":", color="k", lw=0.8)
    ax.set_yticks(range(len(g))); ax.set_yticklabels(g.label); ax.invert_yaxis(); ax.set(title="ROC-AUC by group, test set (95% interval)", xlabel="ROC-AUC")
    fig.tight_layout(); fig.savefig("charts/fairness_auc.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 5.2)); top = imp.head(12).iloc[::-1]
    ax.barh(top.feature, top.auc_drop, xerr=top.auc_drop_sd, color=TEAL); ax.set(title="What the model relies on (drop in AUC when shuffled)", xlabel="Drop in ROC-AUC")
    fig.tight_layout(); fig.savefig("charts/importance.png", dpi=150); plt.close(fig)

    print(json.dumps(card, indent=1)); print(metrics.to_string(index=False)); print(flags.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/diabetic_data.csv")
