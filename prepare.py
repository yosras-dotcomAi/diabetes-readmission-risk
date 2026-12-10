"""Cohort definition and feature preparation for 30-day readmission in diabetic inpatients.

Data: UCI "Diabetes 130-US Hospitals for Years 1999-2008" (Strack et al., 2014), CC BY 4.0.
Prediction time: discharge. Every feature below is known by the end of the encounter.

Cohort rules (each one is tested):
  1. One encounter per patient: the one with the smallest encounter_id. Keeping several
     encounters per patient would let the same patient appear in training and test data.
  2. Encounters ending in death or hospice are removed (a readmission cannot follow).
  3. Target: readmitted == "<30".

Not used as model inputs: weight (97% missing), payer_code (40% missing, and a proxy for
income), race (used only to check fairness afterwards), and the two ID columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "readmit_30d"
# discharge_disposition_id values that mean the patient died or went to hospice
DEATH_HOSPICE = {11, 13, 14, 19, 20, 21}

NUMERIC = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
           "n_diabetes_meds", "n_med_changes"]
CATEGORICAL = ["gender", "admission_type", "admission_source", "discharge_group", "specialty_group",
               "diag_1_group", "diag_2_group", "diag_3_group", "a1c_group", "glucose_group",
               "insulin", "med_change", "diabetes_med"]
FEATURES = NUMERIC + CATEGORICAL
GROUP_COLUMNS = ["age_group", "gender_report", "race_report"]  # for fairness checks only

MED_COLUMNS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
               "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
               "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide", "examide",
               "citoglipton", "insulin", "glyburide-metformin", "glipizide-metformin",
               "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]


def icd9_group(code: object) -> str:
    """Group an ICD-9 diagnosis code into the broad categories used by Strack et al. (2014)."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "missing"
    c = str(code).strip()
    if c.startswith(("V", "E")):
        return "other"
    try:
        v = float(c)
    except ValueError:
        return "other"
    if 250 <= v < 251:
        return "diabetes"
    if 390 <= v <= 459 or v == 785:
        return "circulatory"
    if 460 <= v <= 519 or v == 786:
        return "respiratory"
    if 520 <= v <= 579 or v == 787:
        return "digestive"
    if 800 <= v <= 999:
        return "injury"
    if 710 <= v <= 739:
        return "musculoskeletal"
    if 580 <= v <= 629 or v == 788:
        return "genitourinary"
    if 140 <= v <= 239:
        return "neoplasms"
    return "other"


def _admission_type(i: object) -> str:
    return {1: "emergency", 2: "urgent", 3: "elective"}.get(i, "other")


def _admission_source(i: object) -> str:
    if i in (7,):
        return "emergency_room"
    if i in (1, 2, 3):
        return "referral"
    if i in (4, 5, 6, 10, 18, 22, 25, 26):
        return "transfer"
    return "other"


def _discharge_group(i: object) -> str:
    if i == 1:
        return "home"
    if i in (6, 8):
        return "home_health"
    if i in (3, 4, 5, 22, 23, 24, 30):
        return "facility"
    if i in (2, 9, 10, 15, 16, 17, 27, 28):
        return "hospital_transfer"
    if i == 7:
        return "left_against_advice"
    return "other"


def _a1c_group(v: object) -> str:
    return "not_measured" if pd.isna(v) else {"Norm": "normal", ">7": "above_7", ">8": "above_8"}.get(v, "other")


def _glucose_group(v: object) -> str:
    return "not_measured" if pd.isna(v) else {"Norm": "normal", ">200": "above_200", ">300": "above_300"}.get(v, "other")


def select_cohort(raw: pd.DataFrame) -> pd.DataFrame:
    """Apply the three cohort rules. Returns one row per patient with the target column added."""
    df = raw.copy()
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].isin(DEATH_HOSPICE)].copy()
    df[TARGET] = (df["readmitted"] == "<30").astype(int)
    return df.reset_index(drop=True)


def build_features(cohort: pd.DataFrame, min_specialty: int = 500) -> pd.DataFrame:
    """Turn the cohort into model inputs (FEATURES), the target, and fairness-report columns."""
    d = cohort
    out = pd.DataFrame(index=d.index)
    # age arrives in 10-year bands such as "[70-80)"; the midpoint keeps the order
    out["age_mid"] = d["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(float).mean(axis=1)
    for col in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        out[col] = d[col]
    meds = d[MED_COLUMNS]
    out["n_diabetes_meds"] = (meds != "No").sum(axis=1)
    out["n_med_changes"] = meds.isin(["Up", "Down"]).sum(axis=1)
    out["gender"] = d["gender"].where(d["gender"].isin(["Male", "Female"]), "other")
    out["admission_type"] = d["admission_type_id"].map(_admission_type)
    out["admission_source"] = d["admission_source_id"].map(_admission_source)
    out["discharge_group"] = d["discharge_disposition_id"].map(_discharge_group)
    # medical specialty: keep the common ones, group the rest, keep "missing" as its own group
    spec = d["medical_specialty"].fillna("missing")
    common = spec.value_counts()[lambda s: s >= min_specialty].index
    out["specialty_group"] = spec.where(spec.isin(common) | (spec == "missing"), "other_specialty")
    for k in (1, 2, 3):
        out[f"diag_{k}_group"] = d[f"diag_{k}"].map(icd9_group)
    out["a1c_group"] = d["A1Cresult"].map(_a1c_group)
    out["glucose_group"] = d["max_glu_serum"].map(_glucose_group)
    out["insulin"] = d["insulin"]
    out["med_change"] = d["change"]
    out["diabetes_med"] = d["diabetesMed"]
    # kept for the fairness check only, never given to the model
    out["age_group"] = d["age"].map(lambda a: "under 50" if a in ("[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)")
                                    else "50 to 69" if a in ("[50-60)", "[60-70)")
                                    else "70 to 79" if a == "[70-80)" else "80 and over")
    out["gender_report"] = out["gender"]
    out["race_report"] = d["race"].fillna("Unknown").replace({"AfricanAmerican": "African American"})
    out[TARGET] = d[TARGET].values
    return out


def load_and_prepare(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, na_values=["?"], low_memory=False)
    return build_features(select_cohort(raw))
