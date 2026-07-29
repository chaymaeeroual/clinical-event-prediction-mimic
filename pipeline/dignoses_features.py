import json
from pathlib import Path
import pandas as pd
from tables import load_data

data = load_data()

diagnoses_icd = data["diagnoses_icd"]
d_icd_diagnoses=data["d_icd_diagnoses"]
BASE_DIR = Path(__file__).resolve().parent
with open(BASE_DIR / "mapping" / "chronic_diseases.json", "r") as f:
    CHRONIC_DISEASES = json.load(f)
def create_diagnosis_features(diagnoses_icd, chronic_diseases):
    features = []
    grouped = diagnoses_icd.groupby(["subject_id", "hadm_id"])

    for (subject_id, hadm_id), group in grouped:

        row = {}

        row["subject_id"] = subject_id
        row["hadm_id"] = hadm_id
        unique_codes = set(group["icd_code"].dropna())

        row["nb_diagnoses"] = len(unique_codes)
        primary = group[group["seq_num"] == 1]

        if len(primary) > 0:
            row["primary_diagnosis"] = primary.iloc[0]["icd_code"]
        else:
            row["primary_diagnosis"] = None
        nb_chronic = 0

        for disease, codes in chronic_diseases.items():

            has_disease = int(any(code in unique_codes for code in codes))

            row[disease] = has_disease

            nb_chronic += has_disease

        row["has_chronic_disease"] = int(nb_chronic > 0)

        row["nb_chronic_diseases"] = nb_chronic

        features.append(row)
    return pd.DataFrame(features)
diagnosis_features=create_diagnosis_features(diagnoses_icd,CHRONIC_DISEASES)
diagnosis_features.to_csv(
    "data/features/diagnosis_features.csv",
    index=False
)


