import json
from pathlib import Path

import pandas as pd

from tables import load_data


data = load_data()

procedures_icd = data["procedures_icd"]

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "mapping" / "procedure_groups.json", "r") as f:
    PROCEDURE_GROUPS = json.load(f)


def create_procedure_features(procedures_icd, procedure_groups):

    features = []

    grouped = procedures_icd.groupby(["subject_id", "hadm_id"])

    for (subject_id, hadm_id), group in grouped:

        row = {}

        row["subject_id"] = subject_id
        row["hadm_id"] = hadm_id

        unique_codes = set(group["icd_code"].dropna())

        row["nb_procedures"] = len(unique_codes)


        for feature_name, codes in procedure_groups.items():
            if feature_name in ["dialysis", "mechanical_ventilation"]:
                continue
            has_feature = int(
                any(code in unique_codes for code in codes)
            )

            row[feature_name] = has_feature

        features.append(row)

    return pd.DataFrame(features)

procedure_features=create_procedure_features(procedures_icd,PROCEDURE_GROUPS)
procedure_features.to_csv(
    "data/features/procedure_features.csv",
    index=False
)



