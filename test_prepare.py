import numpy as np
import pandas as pd
import pytest

from prepare import (CATEGORICAL, DEATH_HOSPICE, FEATURES, GROUP_COLUMNS, MED_COLUMNS, NUMERIC, TARGET,
                     build_features, icd9_group, select_cohort)


def make_raw(rows):
    """Small raw frame with every column the pipeline reads. `rows` is a list of dicts of overrides."""
    base = {"encounter_id": 1, "patient_nbr": 1, "race": "Caucasian", "gender": "Female", "age": "[70-80)",
            "admission_type_id": 1, "discharge_disposition_id": 1, "admission_source_id": 7,
            "time_in_hospital": 3, "medical_specialty": "Cardiology", "num_lab_procedures": 40,
            "num_procedures": 1, "num_medications": 12, "number_outpatient": 0, "number_emergency": 0,
            "number_inpatient": 0, "diag_1": "428", "diag_2": "250.1", "diag_3": "401", "number_diagnoses": 8,
            "max_glu_serum": np.nan, "A1Cresult": np.nan, "change": "No", "diabetesMed": "Yes",
            "readmitted": "NO", **{m: "No" for m in MED_COLUMNS}}
    return pd.DataFrame([{**base, **r} for r in rows])


# ---------------------------------------------------------------- cohort rules
def test_keeps_one_encounter_per_patient_the_earliest_id():
    raw = make_raw([{"encounter_id": 30, "patient_nbr": 7, "readmitted": "<30"},
                    {"encounter_id": 10, "patient_nbr": 7, "readmitted": "NO"},
                    {"encounter_id": 20, "patient_nbr": 8}])
    c = select_cohort(raw)
    assert c["patient_nbr"].is_unique and len(c) == 2
    assert c.loc[c.patient_nbr == 7, "encounter_id"].item() == 10
    assert c.loc[c.patient_nbr == 7, TARGET].item() == 0  # the earlier encounter was not a readmission


@pytest.mark.parametrize("code", sorted(DEATH_HOSPICE))
def test_death_and_hospice_are_removed(code):
    c = select_cohort(make_raw([{"encounter_id": 1, "patient_nbr": 1, "discharge_disposition_id": code},
                                {"encounter_id": 2, "patient_nbr": 2}]))
    assert list(c["patient_nbr"]) == [2]


def test_patient_is_dropped_when_first_encounter_is_death_not_replaced_by_a_later_one():
    raw = make_raw([{"encounter_id": 1, "patient_nbr": 5, "discharge_disposition_id": 11},
                    {"encounter_id": 2, "patient_nbr": 5, "discharge_disposition_id": 1}])
    assert select_cohort(raw).empty


@pytest.mark.parametrize("value, expected", [("<30", 1), (">30", 0), ("NO", 0)])
def test_target_is_readmission_within_30_days_only(value, expected):
    assert select_cohort(make_raw([{"readmitted": value}]))[TARGET].item() == expected


# ---------------------------------------------------------------- ICD-9 grouping
@pytest.mark.parametrize("code, group", [
    ("250.83", "diabetes"), ("250", "diabetes"), ("428", "circulatory"), ("414", "circulatory"),
    ("459", "circulatory"), ("785", "circulatory"), ("460", "respiratory"), ("519", "respiratory"),
    ("786", "respiratory"), ("520", "digestive"), ("579", "digestive"), ("787", "digestive"),
    ("820", "injury"), ("999", "injury"), ("715", "musculoskeletal"), ("599", "genitourinary"),
    ("788", "genitourinary"), ("157", "neoplasms"), ("V45", "other"), ("E909", "other"), ("319", "other"),
    ("abc", "other"), (None, "missing"), (float("nan"), "missing"),
])
def test_icd9_groups(code, group):
    assert icd9_group(code) == group


# ---------------------------------------------------------------- features
def test_features_have_no_missing_values_and_expected_columns():
    f = build_features(select_cohort(make_raw([{"encounter_id": i, "patient_nbr": i} for i in range(1, 6)])))
    assert not f[FEATURES].isna().any().any()
    assert set(FEATURES) <= set(f.columns) and TARGET in f.columns and set(GROUP_COLUMNS) <= set(f.columns)


def test_sensitive_and_leaky_columns_are_not_model_inputs():
    banned = {"race", "payer_code", "weight", "encounter_id", "patient_nbr", "readmitted", TARGET,
              "race_report", "age_group", "gender_report", "discharge_disposition_id"}
    assert banned.isdisjoint(FEATURES)
    assert len(set(NUMERIC) | set(CATEGORICAL)) == len(FEATURES) == len(NUMERIC) + len(CATEGORICAL)


def test_age_midpoint_and_medication_counts():
    meds = {m: "No" for m in MED_COLUMNS}
    meds.update({"metformin": "Steady", "insulin": "Up", "glipizide": "Down"})
    f = build_features(select_cohort(make_raw([{"age": "[70-80)", **meds}])))
    assert f["age_mid"].item() == 75.0
    assert f["n_diabetes_meds"].item() == 3 and f["n_med_changes"].item() == 2


def test_a1c_and_glucose_groups():
    f = build_features(select_cohort(make_raw([
        {"encounter_id": 1, "patient_nbr": 1, "A1Cresult": ">8", "max_glu_serum": np.nan},
        {"encounter_id": 2, "patient_nbr": 2, "A1Cresult": "Norm", "max_glu_serum": ">300"},
        {"encounter_id": 3, "patient_nbr": 3, "A1Cresult": np.nan, "max_glu_serum": "Norm"}])))
    assert list(f["a1c_group"]) == ["above_8", "normal", "not_measured"]
    assert list(f["glucose_group"]) == ["not_measured", "above_300", "normal"]


def test_rare_specialties_are_grouped_and_missing_kept_separate():
    rows = [{"encounter_id": i, "patient_nbr": i, "medical_specialty": "Cardiology"} for i in range(1, 7)]
    rows += [{"encounter_id": 7, "patient_nbr": 7, "medical_specialty": "Rare"},
             {"encounter_id": 8, "patient_nbr": 8, "medical_specialty": np.nan}]
    f = build_features(select_cohort(make_raw(rows)), min_specialty=3)
    assert f.loc[6, "specialty_group"] == "other_specialty" and f.loc[7, "specialty_group"] == "missing"
    assert f.loc[0, "specialty_group"] == "Cardiology"


def test_report_columns_for_fairness_are_clean():
    f = build_features(select_cohort(make_raw([
        {"encounter_id": 1, "patient_nbr": 1, "race": np.nan, "age": "[20-30)", "gender": "Unknown/Invalid"},
        {"encounter_id": 2, "patient_nbr": 2, "race": "AfricanAmerican", "age": "[85-90)".replace("85-90", "80-90")}])))
    assert list(f["race_report"]) == ["Unknown", "African American"]
    assert list(f["age_group"]) == ["under 50", "80 and over"]
    assert f.loc[0, "gender"] == "other"
