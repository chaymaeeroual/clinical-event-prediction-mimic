import json
import pandas as pd
from pathlib import Path

from tables import tables_cleaning

# ==========================
# Chemins
# ==========================

BASE_DIR = Path(__file__).resolve().parent

MAPPING_DIR = BASE_DIR / "mapping"

# ==========================
# Chargement des dictionnaires
# ==========================

with open(MAPPING_DIR / "procedure_groups.json", "r") as f:
    PROCEDURE_GROUPS = json.load(f)

with open(MAPPING_DIR / "medication_groups.json", "r") as f:
    MEDICATION_GROUPS = json.load(f)

# ==========================
# Chargement des données
# ==========================

data = tables_cleaning()

admissions = data["admissions"]
transfers_cleann = data["transfers_cleann"]
procedures = data["procedures_icd"]
prescriptions = data["prescriptions"]


# 
# Conversion des dates

admissions["admittime"] = pd.to_datetime(admissions["admittime"])
admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
admissions["deathtime"] = pd.to_datetime(admissions["deathtime"])

transfers_cleann["intime"] = pd.to_datetime(transfers_cleann["intime"])

procedures["chartdate"] = pd.to_datetime(procedures["chartdate"])

prescriptions["starttime"] = pd.to_datetime(
    prescriptions["starttime"]
)

events = []

# =====================================================
# 1 HOSPITAL ADMISSION
# =====================================================

for _, row in admissions.iterrows():

    if pd.notna(row["admittime"]):

        events.append({

            "subject_id": row["subject_id"],
            "hadm_id": row["hadm_id"],
            "clinical_event": "HOSPITAL_ADMISSION",
            "clinical_event_time": row["admittime"]

        })

# =====================================================
# 2 ICU ADMISSION
# =====================================================

ICU_KEYWORDS = [
    "ICU",
    "MICU",
    "SICU",
    "CCU",
    "CVICU",
    "TSICU",
    "NICU",
    "PICU"
]

for _, row in transfers_cleann.iterrows():

    careunit = str(row["careunit"]).upper()

    if any(keyword in careunit for keyword in ICU_KEYWORDS):

        if pd.notna(row["intime"]):

            events.append({

                "subject_id": row["subject_id"],
                "hadm_id": row["hadm_id"],
                "clinical_event": "ICU_ADMISSION",
                "clinical_event_time": row["intime"]

            })

# =====================================================
# 3 DIALYSIS START
# =====================================================

dialysis = procedures[
    procedures["icd_code"].isin(
        PROCEDURE_GROUPS["dialysis"]
    )
].copy()

dialysis = dialysis[dialysis["chartdate"].notna()]

dialysis = (
    dialysis
    .sort_values("chartdate")
    .groupby(["subject_id", "hadm_id"], as_index=False)
    .first()
)

for _, row in dialysis.iterrows():

    events.append({

        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "clinical_event": "DIALYSIS_START",
        "clinical_event_time": row["chartdate"]

    })

# =====================================================
# 4 MECHANICAL VENTILATION START
# =====================================================

ventilation = procedures[
    procedures["icd_code"].isin(
        PROCEDURE_GROUPS["mechanical_ventilation"]
    )
].copy()

ventilation = ventilation[
    ventilation["chartdate"].notna()
]

ventilation = (
    ventilation
    .sort_values("chartdate")
    .groupby(["subject_id", "hadm_id"], as_index=False)
    .first()
)

for _, row in ventilation.iterrows():

    events.append({

        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "clinical_event": "MECHANICAL_VENTILATION_START",
        "clinical_event_time": row["chartdate"]

    })

# =====================================================
# 5 HOSPITAL DEATH
# =====================================================

death = admissions[
    admissions["deathtime"].notna()
]

for _, row in death.iterrows():

    events.append({

        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "clinical_event": "HOSPITAL_DEATH",
        "clinical_event_time": row["deathtime"]

    })

# =====================================================
# 6 HOSPITAL DISCHARGE
# =====================================================

discharge = admissions[
    admissions["dischtime"].notna()
]

for _, row in discharge.iterrows():

    events.append({

        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "clinical_event": "HOSPITAL_DISCHARGE",
        "clinical_event_time": row["dischtime"]

    })



events = pd.DataFrame(events)

events = events.dropna(subset=["clinical_event_time"])

events = events.drop_duplicates()

events = events.sort_values(
    ["subject_id", "hadm_id", "clinical_event_time"]
).reset_index(drop=True)

events["event_order"] = (
    events.groupby(["subject_id", "hadm_id"])
          .cumcount() + 1
)

print(events.head())

print(events["clinical_event"].value_counts())

events.to_csv(
    "data/events/events.csv",
    index=False
)