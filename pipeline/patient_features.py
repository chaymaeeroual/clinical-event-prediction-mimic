import pandas as pd

from tables import load_data

data = load_data()
patients = data["patients"].copy()


patient_features = patients[
    [
        "subject_id",
        "gender",
        "anchor_age"
    ]
].copy()

# Encodage du sexe
patient_features["gender"] = patient_features["gender"].map(
    {
        "M": 1,
        "F": 0
    }
)

patient_features.to_csv(
    "data/features/patients_features.csv",
    index=False
)