import json
import pandas as pd
from pathlib import Path

from tables import tables_cleaning

# =====================================================
# Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
MAPPING_DIR = BASE_DIR / "mapping"

# =====================================================
# Load mappings
# =====================================================

with open(MAPPING_DIR / "procedure_groups.json", "r") as f:
    PROCEDURE_GROUPS = json.load(f)

# =====================================================
# Load data
# =====================================================

data = tables_cleaning()

admissions = data["admissions"].copy()
transfers = data["transfers_cleann"].copy()
procedures = data["procedures_icd"].copy()

# =====================================================
# Datetime conversion
# =====================================================

admissions["admittime"] = pd.to_datetime(admissions["admittime"])
admissions["dischtime"] = pd.to_datetime(admissions["dischtime"])
admissions["deathtime"] = pd.to_datetime(admissions["deathtime"])

transfers["intime"] = pd.to_datetime(transfers["intime"])
transfers["outtime"] = pd.to_datetime(transfers["outtime"])

procedures["chartdate"] = pd.to_datetime(procedures["chartdate"])

# =====================================================
# Event list
# =====================================================

events = []

# =====================================================
# 1 Hospital Admission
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
# 2 ICU Stay Start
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

icu_events = transfers[
    transfers["careunit"]
    .fillna("")
    .str.upper()
    .apply(
        lambda x: any(keyword in x for keyword in ICU_KEYWORDS)
    )
]

icu_events = (
    icu_events
    .sort_values("intime")
    .groupby(["subject_id", "hadm_id"], as_index=False)
    .first()
)

for _, row in icu_events.iterrows():

    events.append({

        "subject_id": row["subject_id"],
        "hadm_id": row["hadm_id"],
        "clinical_event": "ICU_STAY_START",
        "clinical_event_time": row["intime"]

    })

# =====================================================
# 3 Dialysis Start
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
# 4 Mechanical Ventilation Start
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
# 5 Hospital Death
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
# 6 Hospital Discharge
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

# =====================================================
# Create DataFrame
# =====================================================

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

# =====================================================
# Save
# =====================================================

print(events.head())

print("\nEvent counts:")
print(events["clinical_event"].value_counts())

print("\nMissing values:")
print(events.isnull().sum())

events.to_csv(
    "data/events/events.csv",
    index=False
)