import pandas as pd
import json
from tables import load_data
from pathlib import Path

data = load_data()
prescriptions= data["prescriptions"]

BASE_DIR = Path(__file__).resolve().parent
MAPPING_DIR = BASE_DIR / "mapping"
MAPPING_DIR.mkdir(exist_ok=True)


MEDICATION_KEYWORDS = {

    "antibiotics": [
        "amoxicillin",
        "ampicillin",
        "cef",
        "ciprofloxacin",
        "vancomycin",
        "meropenem",
        "piperacillin",
        "tazobactam",
        "azithromycin",
        "levofloxacin"
    ],

    "insulin": [
        "insulin"
    ],

    "anticoagulants": [
        "heparin",
        "warfarin",
        "enoxaparin",
        "apixaban",
        "rivaroxaban",
        "dabigatran"
    ],

    "vasopressors": [
        "norepinephrine",
        "epinephrine",
        "dopamine",
        "vasopressin",
        "phenylephrine"
    ],

    "opioids": [
        "morphine",
        "fentanyl",
        "hydromorphone",
        "oxycodone",
        "tramadol"
    ],

    "antihypertensives": [
        "lisinopril",
        "enalapril",
        "losartan",
        "amlodipine",
        "metoprolol"
    ],

    "diuretics": [
        "furosemide",
        "bumetanide",
        "spironolactone",
        "hydrochlorothiazide"
    ],

    "steroids": [
        "prednisone",
        "methylprednisolone",
        "hydrocortisone",
        "dexamethasone"
    ]
}

MEDICATION_GROUPS = {}

for group, keywords in MEDICATION_KEYWORDS.items():

    drugs = []

    for keyword in keywords:

        result = prescriptions[
            prescriptions["drug"].str.contains(
                keyword,
                case=False,
                na=False
            )
        ]

        drugs.extend(result["drug"].unique().tolist())

    MEDICATION_GROUPS[group] = sorted(set(drugs))

with open(MAPPING_DIR / "medication_groups.json", "w") as f:
    json.dump(MEDICATION_GROUPS, f, indent=4)