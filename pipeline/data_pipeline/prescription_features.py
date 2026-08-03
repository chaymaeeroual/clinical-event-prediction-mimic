import json
from pathlib import Path
import pandas as pd
from tables import load_data


data = load_data()

prescriptions = data["prescriptions"]

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "mapping" / "medication_groups.json", "r") as f:
    MEDICATION_GROUPS = json.load(f)

prescriptions["drug"] = prescriptions["drug"].fillna("").str.lower()
prescriptions["route"] = prescriptions["route"].fillna("Unknown")

prescriptions["starttime"] = pd.to_datetime(
    prescriptions["starttime"],
    errors="coerce"
)

prescriptions["stoptime"] = pd.to_datetime(
    prescriptions["stoptime"],
    errors="coerce"
)

prescriptions["duration_days"] = (
    prescriptions["stoptime"] - prescriptions["starttime"]
).dt.total_seconds() / 86400

prescriptions["duration_days"] = prescriptions["duration_days"].clip(lower=0)
prescriptions["duration_days"] = prescriptions["duration_days"].fillna(0)




features = []

grouped = prescriptions.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # Nombre de prescriptions
    row["nb_prescriptions"] = len(group)

    # Durée totale des traitements
    row["prescription_duration"] = group["duration_days"].sum()

    # Nombre de routes différentes
    row["nb_routes"] = group["route"].nunique()

    drugs = group["drug"].tolist()
    row["prescription_starttime"] = group["starttime"].min()

    row["prescription_stoptime"] = group["stoptime"].max()

    for category, keywords in MEDICATION_GROUPS.items():

        has_drug = 0

        for drug in drugs:

            if any(keyword in drug for keyword in keywords):
                has_drug = 1
                break

        row[f"{category}_prescription"] = has_drug

    features.append(row)




prescription_features = pd.DataFrame(features)

prescription_features.to_csv(
    "data/features/prescription_features.csv",
    index=False
)