"""
Diabetes 30-day readmission risk: an honest look at what a model can and cannot do.

The dashboard reads the files in results/ and charts/, which `python run_pipeline.py` writes.
Data: UCI "Diabetes 130-US Hospitals for Years 1999-2008" (CC BY 4.0). Not for clinical use.
Run locally:  streamlit run app.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = Path(__file__).parent
TEAL, AMBER, GREY, RED = "#2a9d8f", "#e9a23b", "#8d99ae", "#d1495b"

st.set_page_config(page_title="Diabetes readmission risk", page_icon="🩺", layout="wide")


@st.cache_data
def load():
    r = HERE / "results"
    return (json.load(open(r / "model_card.json")), pd.read_csv(r / "metrics.csv"), pd.read_csv(r / "flag_table.csv"),
            pd.read_csv(r / "group_metrics.csv"), pd.read_csv(r / "importance.csv"),
            pd.read_csv(r / "test_predictions.csv"), pd.read_csv(r / "decision_curve.csv"))


card, metrics, flags, groups, importance, preds, dcurve = load()
best = metrics.iloc[-1]

st.title("🩺 Diabetes 30-day readmission risk")
st.caption("Real public data (101,766 hospital encounters, 130 US hospitals, 1999 to 2008). "
           "A learning project, not a clinical tool.")
st.warning(f"**The honest headline:** the model ranks patients only modestly better than chance "
           f"(ROC-AUC {best.roc_auc:.2f}, 95% interval {best.roc_auc_low:.2f} to {best.roc_auc_high:.2f}). "
           "That matches what is usually reported for this dataset. This dashboard shows what that does and "
           "does not allow, instead of hiding it.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["The question", "How well it works", "Follow-up planner",
                                        "Fairness check", "Method and limits"])

# ---------------------------------------------------------------- tab 1
with tab1:
    st.subheader("Can we tell, at discharge, who will come back within 30 days?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hospital encounters", f"{card['raw_encounters']:,}")
    c2.metric("Patients after cohort rules", f"{card['cohort_patients']:,}",
              help="One encounter per patient (the earliest), with deaths and hospice discharges removed.")
    c3.metric("Readmitted within 30 days", f"{card['readmitted_30d']:,}", f"{card['readmit_rate_pct']:.1f}%", delta_color="off")
    c4.metric("Held-out test patients", f"{card['test']:,}", f"{card['test_readmitted']:,} readmitted", delta_color="off")
    st.markdown(
        "**How it is set up**\n"
        "- **One row per patient.** Several rows for the same patient would let the model see a patient in training "
        "and again in testing, which flatters the results.\n"
        "- **Prediction time is discharge.** Only information known by the end of the stay is used.\n"
        "- **Three separate parts:** 60% to fit, 20% to choose between models, 20% test set used once to report results.\n"
        "- **Left out on purpose:** race (used only to check fairness afterwards), payer code (a proxy for income), "
        "weight (97% missing) and the ID columns.")
    st.image(str(HERE / "charts" / "importance.png"), caption="What the model relies on most. How a patient leaves the "
             "hospital matters more than anything else, followed by earlier inpatient stays.", width=620)

# ---------------------------------------------------------------- tab 2
with tab2:
    st.subheader("Test-set performance, with 95% intervals")
    show = metrics.copy()
    table = pd.DataFrame({
        "Model": show["model"],
        "ROC-AUC": [f"{a:.3f} ({l:.3f} to {h:.3f})" for a, l, h in zip(show.roc_auc, show.roc_auc_low, show.roc_auc_high)],
        "Average precision": [f"{a:.3f} ({l:.3f} to {h:.3f})" for a, l, h in zip(show.pr_auc, show.pr_auc_low, show.pr_auc_high)],
        "Brier score": [("n/a" if pd.isna(b) else f"{b:.4f}") for b in show.brier]})
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption(f"A model with no skill would score an ROC-AUC of 0.5 and an average precision of about "
               f"{show.prevalence_test.iloc[0]:.3f}, the readmission rate in the test set.")
    left, right = st.columns([3, 2])
    left.image(str(HERE / "charts" / "roc_pr.png"), width="stretch")
    right.image(str(HERE / "charts" / "calibration.png"), width="stretch")
    st.markdown(
        f"**Calibration.** The risk scores can be read as probabilities: calibration slope "
        f"{card['calibration_slope_after']:.2f} and intercept {card['calibration_intercept_after']:.2f} (1 and 0 would be perfect). "
        f"Calibration method chosen on the validation set only: *{card['calibration_method']}*.")

# ---------------------------------------------------------------- tab 3
with tab3:
    st.subheader("What would a follow-up programme for the highest-risk patients look like?")
    st.caption("The model's output is turned into numbers per 1,000 discharges. The money figures use **your assumptions**, "
               "because the data does not contain costs or the effect of any programme.")
    a1, a2, a3 = st.columns(3)
    share = a1.slider("Share of discharges flagged for follow-up", 1, 40, 10, 1, format="%d%%") / 100
    readm_cost = a2.number_input("Cost of one readmission (assumption)", 0, 200000, 10000, 500)
    follow_cost = a3.number_input("Cost of one follow-up (assumption)", 0, 20000, 150, 10)
    eff = st.slider("Share of readmissions the follow-up prevents (assumption)", 0, 50, 10, 1, format="%d%%") / 100

    d = preds.sort_values("risk_score", ascending=False).reset_index(drop=True)
    n, total_pos = len(d), int(d["readmit_30d"].sum())
    cum = d["readmit_30d"].cumsum().to_numpy()
    def stats(f):
        k = max(1, int(round(f * n)))
        tp = float(cum[k - 1])
        caught = 1000 * tp / n
        return k, caught, tp / k, tp / total_pos, 1000 * f
    k, caught, prec, rec, flagged = stats(share)
    prevented = caught * eff
    net = prevented * readm_cost - flagged * follow_cost
    breakeven = (flagged * follow_cost) / (caught * readm_cost) if caught * readm_cost > 0 else float("nan")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Flagged per 1,000 discharges", f"{flagged:.0f}")
    m2.metric("Readmissions among them", f"{caught:.1f}", f"{rec * 100:.0f}% of all readmissions", delta_color="off")
    m3.metric("Flagged patients who return", f"{prec * 100:.1f}%",
              f"{prec / (total_pos / n):.1f} times the average", delta_color="off")
    m4.metric("Net result per 1,000 discharges", f"{net:,.0f}", "under your assumptions", delta_color="off")
    st.info(f"Under these assumptions the programme pays for itself only if it prevents at least **{breakeven * 100:.0f}%** of "
            f"the readmissions among flagged patients. Most flagged patients ({(1 - prec) * 100:.0f}%) would not have returned anyway.")

    shares = np.arange(0.01, 0.401, 0.01)
    nets = []
    for f in shares:
        _, c_, _, _, fl = stats(f)
        nets.append(c_ * eff * readm_cost - fl * follow_cost)
    fig = go.Figure(go.Scatter(x=shares * 100, y=nets, mode="lines", line=dict(color=TEAL), name="Net result"))
    fig.add_hline(y=0, line_color=GREY)
    fig.add_vline(x=share * 100, line_dash="dot", line_color=AMBER)
    fig.update_layout(title="Net result per 1,000 discharges, by share flagged (your assumptions)",
                      xaxis_title="Share of discharges flagged (%)", yaxis_title="Net result", height=340)
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Without any cost assumption:** the decision curve compares the model with flagging everyone or no one. "
                "A higher curve means more benefit at that risk threshold.")
    st.image(str(HERE / "charts" / "decision_curve.png"), width=520)
    st.caption("Simplifications: no limit on follow-up capacity, the same effect for every patient, and costs that do not "
               "vary. Real programmes differ.")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.subheader("Does it work equally well for different groups?")
    st.caption("Flags use a cut-off fixed on the validation set (the top 10% of risk), then applied to the test set. "
               "Groups with fewer than 30 readmissions are shown without an AUC, because it would not be reliable.")
    kind = st.radio("Group by", ["Age", "Gender", "Race"], horizontal=True)
    g = groups[(groups.group_type == kind) & (groups.patients >= 20)].copy()
    out = pd.DataFrame({"Group": g["group"], "Patients": g["patients"], "Readmissions": g["readmissions"],
                        "Observed rate": (g["observed_rate"] * 100).round(1).astype(str) + "%",
                        "Mean predicted": (g["mean_predicted"] * 100).round(1).astype(str) + "%",
                        "Flagged": (g["flag_rate"] * 100).round(1).astype(str) + "%",
                        "Readmissions caught": (g["recall_at_cutoff"] * 100).round(0).astype(int).astype(str) + "%",
                        "ROC-AUC (95% interval)": [("too few events" if pd.isna(a) else f"{a:.3f} ({l:.3f} to {h:.3f})")
                                                   for a, l, h in zip(g.roc_auc, g.auc_low, g.auc_high)]})
    st.dataframe(out, hide_index=True, width="stretch")
    scored = g[g.roc_auc.notna()]
    if len(scored):
        fig = go.Figure(go.Scatter(x=scored.roc_auc, y=scored["group"], mode="markers",
                                   error_x=dict(type="data", symmetric=False, array=scored.auc_high - scored.roc_auc,
                                                arrayminus=scored.roc_auc - scored.auc_low, color=GREY),
                                   marker=dict(color=TEAL, size=10)))
        fig.add_vline(x=float(best.roc_auc), line_dash="dot", line_color=AMBER)
        fig.update_layout(title="ROC-AUC by group (dotted line: all patients)", xaxis_title="ROC-AUC", height=260 + 40 * len(scored))
        st.plotly_chart(fig, width="stretch")
    age = groups[(groups.group_type == "Age") & groups.roc_auc.notna()]
    lowest = age.loc[age.roc_auc.idxmin()]
    others = age.drop(lowest.name).roc_auc
    aa = groups[(groups.group_type == "Race") & (groups["group"] == "African American")]
    notes = [f"The ROC-AUC is lowest for the age group **{lowest['group']}** ({lowest.roc_auc:.2f}, against {others.min():.2f} to "
             f"{others.max():.2f} for the other age groups). The intervals overlap slightly, so this is a signal to investigate, "
             "not a firm finding."]
    if len(aa):
        r = aa.iloc[0]
        notes.append(f"For African American patients the average predicted risk ({r.mean_predicted * 100:.1f}%) is below the "
                     f"observed rate ({r.observed_rate * 100:.1f}%), so the model under-predicts for this group.")
    st.markdown("**What stands out.** " + " ".join(notes) + " Small groups have too few events to judge. These are checks on one "
                "dataset, not proof that the model is fair or unfair.")

# ---------------------------------------------------------------- tab 5
with tab5:
    st.subheader("Method")
    st.markdown(
        f"- **Cohort:** first encounter per patient (smallest encounter ID), excluding discharges to death or hospice. "
        f"{card['raw_encounters']:,} encounters from {card['raw_patients']:,} patients become {card['cohort_patients']:,} patients, "
        f"of whom {card['readmitted_30d']:,} ({card['readmit_rate_pct']:.1f}%) were readmitted within 30 days.\n"
        f"- **Inputs:** {card['n_features']} variables known at discharge: age, gender, admission and discharge details, length "
        "of stay, counts of procedures, medications and diagnoses, earlier visits in the past year, the three main diagnosis "
        "groups, HbA1c and glucose testing, and diabetes medication changes.\n"
        f"- **Models:** logistic regression (penalty chosen on validation) and gradient boosting. The better one on validation "
        f"average precision was **{card['chosen_model']}**. A one-line rule (number of inpatient stays in the past year) is the baseline.\n"
        "- **Uncertainty:** 95% intervals from 500 bootstrap resamples of the test set.\n"
        f"- **Reproducible:** fixed random seed ({card['seed']}); every choice is made before the test set is looked at.")
    st.subheader("Limits")
    st.markdown(
        "- **Modest accuracy.** An ROC-AUC near 0.65 is far from a reliable individual prediction. Used alone it would "
        "mislabel many patients.\n"
        "- **Old US data (1999 to 2008)** from 130 hospitals. Practice, populations and coding have changed, and Gulf hospitals "
        "differ.\n"
        "- **Only the first encounter per patient** is used, which leaves out patients with repeated stays.\n"
        "- **No cost, capacity or intervention data.** The planner uses assumptions you set.\n"
        "- **Readmission is only a proxy** for quality of care, and 30-day readmission to *other* hospitals is not captured.\n"
        "- **Not for clinical use.**")
    st.caption("Data: Strack B. et al., Impact of HbA1c measurement on hospital readmission rates, BioMed Research "
               "International, 2014. UCI Machine Learning Repository, dataset 296, licence CC BY 4.0.")
