# Diabetes 30-Day Readmission Risk: What a Model Can and Cannot Tell Us

> **Note on data:** This project uses a real, public, de-identified dataset (UCI "Diabetes 130-US Hospitals for Years 1999-2008", licence CC BY 4.0). It is a **learning and portfolio project**, not a clinical tool and not medical advice.

## The question

Can we tell, at the moment of discharge, which patients with diabetes will be readmitted to hospital within 30 days, and is that good enough to act on?

## The answer in four lines

1. **Only modestly.** On a held-out test set the best model reaches a ROC-AUC of **0.645** (95% interval 0.629 to 0.659), where 0.5 is chance. This is in line with what is reported for this dataset.
2. **Better than a simple rule** (prior-year inpatient stays alone: 0.539), and the risk scores are **well calibrated** (slope 0.96), so they can be read as probabilities.
3. **Useful for ranking, not for deciding about one patient.** Flagging the top 10% of discharges finds 22% of readmissions, and 81% of the flagged patients would not have returned anyway.
4. **Performance is not equal across groups.** It is lowest for patients aged 80 and over, and the model under-predicts risk for African American patients. Both are reported below.

## Cohort and design

| Step | Patients | Note |
|---|---|---|
| Encounters in the file | 101,766 | 71,518 unique patients |
| After cohort rules | 69,973 | one encounter per patient (the earliest); deaths and hospice discharges removed |
| Readmitted within 30 days | 6,277 | 9.0% |
| Training / validation / test | 41,983 / 13,995 / 13,995 | 60 / 20 / 20, stratified; test set has 1,255 readmissions |

Choices that protect the results from flattering themselves:

- **One row per patient.** The same patient can never appear in both training and test data.
- **Prediction time is discharge.** Only information known by the end of the stay is used (24 inputs).
- **Left out on purpose:** race (used only to check fairness afterwards), payer code (a proxy for income), weight (97% missing) and the ID columns.
- **The test set is used once.** The model, its penalty and its calibration are all chosen on the validation set.
- **Uncertainty everywhere:** 95% intervals from 500 bootstrap resamples of the test set.
- **Reproducible:** fixed random seed (42).

## Results

| Model | ROC-AUC (95% interval) | Average precision (95% interval) |
|---|---|---|
| Rule: prior-year inpatient stays | 0.539 (0.528 to 0.549) | 0.108 (0.100 to 0.118) |
| Logistic regression | 0.638 (0.622 to 0.652) | 0.146 (0.134 to 0.160) |
| **Gradient boosting (chosen)** | **0.645** (0.629 to 0.659) | **0.158** (0.146 to 0.175) |

A model with no skill scores an average precision of about 0.090, the readmission rate in the test set. Gradient boosting was chosen over logistic regression because it scored higher on the validation set (0.172 against 0.159 average precision).

![ROC and precision-recall curves](charts/roc_pr.png)

A 2026 preprint on the same dataset ([arXiv:2611.25236](https://arxiv.org/pdf/2611.25236), not peer reviewed, different cohort rules) reports a structured-data baseline ROC-AUC of 0.648 and describes earlier structured-data models as typically between 0.62 and 0.68. The result here sits in that range.

### What the model relies on

![What the model relies on](charts/importance.png)

How the patient leaves hospital matters most (shuffling it drops the ROC-AUC by 0.067), followed by inpatient stays in the past year (0.021), the main diagnosis group (0.011) and age (0.008).

### Calibration

![Calibration](charts/calibration.png)

Calibration slope 0.96 and intercept -0.08 (1 and 0 would be perfect). Whether to recalibrate (none, Platt or isotonic) was decided by cross-validated Brier score on the validation set only: 0.0791, 0.0791 and 0.0792. The differences are tiny, so no recalibration was applied.

### What a follow-up programme would look like

If the 10% of discharges with the highest risk were flagged for follow-up:

| Flagged share | Flagged per 1,000 | Readmissions found per 1,000 | Flagged who return | Share of all readmissions found |
|---|---|---|---|---|
| 5% | 50 | 10.3 | 20.6% | 11% |
| 10% | 100 | 19.4 | 19.4% | 22% |
| 15% | 150 | 25.9 | 17.3% | 29% |
| 20% | 200 | 32.1 | 16.0% | 36% |
| 30% | 300 | 43.2 | 14.4% | 48% |

![Decision curve](charts/decision_curve.png)

The decision curve compares the model with flagging everyone or no one, without assuming any costs. The model gives more net benefit than flagging everyone from a risk threshold of about 4% upward, but the gain is small. The dashboard adds a planner where you enter your own cost and effect assumptions, because the data contains neither.

### Fairness check

A cut-off fixed on the validation set (top 10% of risk) was applied to the test set.

![ROC-AUC by group](charts/fairness_auc.png)

- **Age:** the ROC-AUC is lowest for patients aged **80 and over** (0.59, against 0.64 to 0.65 for the other age groups). The intervals overlap slightly, so this is a signal to investigate, not a firm finding.
- **Race:** for African American patients the average predicted risk is 8.5% against an observed rate of 9.7%, so the model under-predicts for this group.
- **Small groups** (Asian, Hispanic, Other, Unknown) have fewer than 30 readmissions in the test set, so no AUC is reported for them.
- **Gender:** performance is similar for women and men.

These are checks on one dataset. They do not prove the model is fair or unfair.

## Interactive dashboard

`app.py` is a Streamlit dashboard with five tabs: the question, how well it works, a follow-up planner, the fairness check, and method and limits. It reads the files in `results/` and `charts/`, so it does not need the raw data.

## How to run

```
pip install -r requirements.txt
# download diabetic_data.csv from the UCI page below and put it in data/
python run_pipeline.py data/diabetic_data.csv   # about one minute; writes results/ and charts/
streamlit run app.py
pip install pytest && python -m pytest          # 58 tests
```

Data: https://archive.ics.uci.edu/dataset/296/diabetes+130-us-hospitals-for-years-1999-2008

## Files

| File | Purpose |
|---|---|
| `prepare.py` | Cohort rules, ICD-9 grouping and feature preparation |
| `models.py` | Models, calibration, bootstrap intervals, decision curve, fairness table |
| `run_pipeline.py` | Runs the whole analysis and writes `results/` and `charts/` |
| `app.py` | Streamlit dashboard |
| `test_prepare.py`, `test_models.py` | 58 unit tests |
| `results/` | Metrics, predictions on the test set (no identifiers), fairness and decision-curve tables |
| `charts/` | Figures used in this README |

## Limitations

- **Modest accuracy.** An ROC-AUC near 0.65 is far from a reliable prediction for an individual patient.
- **Old US data (1999 to 2008)** from 130 hospitals. Practice, populations and coding have changed, and Gulf hospitals differ.
- **Only the first encounter per patient** is used, which leaves out patients with repeated stays.
- **No cost, capacity or intervention data.** The planner uses assumptions you set.
- **Readmission is a proxy** for quality of care, and readmissions to other hospitals are not captured.
- **Not for clinical use.**

## Data and licence

Strack B, DeShazo JP, Gennings C, et al. Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International* 2014. UCI Machine Learning Repository, dataset 296. Licence CC BY 4.0.

## Author

**Yosra El Nagar**, Cath Lab Head Nurse moving into Healthcare Data Analytics. [LinkedIn](https://www.linkedin.com/in/yosra-nagar-9a6862118/)
