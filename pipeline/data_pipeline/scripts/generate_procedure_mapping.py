import pandas as pd
import json
from tables import load_data
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MAPPING_DIR = BASE_DIR / "mapping"
MAPPING_DIR.mkdir(exist_ok=True)

data = load_data()
d_icd_procedures = data["d_icd_procedures"]
procedures_icd = data["procedures_icd"]


PROCEDURE_KEYWORDS = {

   "major_surgery": [
    "transplant",
    "bypass",
    "craniotomy",
    "lobectomy",
    "colectomy",
    "nephrectomy",
    "hepatectomy",
    "gastrectomy",
    "thoracotomy"
    ],

    "cardiac_procedure": [
    "coronary artery bypass",
    "coronary bypass",
    "angioplasty",
    "heart valve",
    "valve replacement",
    "pacemaker",
    "cardiac catheterization"
    ],

    "respiratory_procedure": [
        "lung",
        "respiratory",
        "tracheostomy",
        "bronchoscopy"
    ],

    "digestive_procedure": [
        "stomach",
        "colon",
        "intestinal",
        "liver",
        "gastro",
        "cholecystectomy"
    ],

    "neurological_procedure": [
        "brain",
        "craniotomy",
        "spinal",
        "neurosurgical"
    ],

    "renal_procedure": [
        "kidney",
        "renal"
    ],

    "dialysis": [
        "dialysis",
        "hemodialysis",
        "peritoneal dialysis"
    ],

    "mechanical_ventilation": [
        "mechanical ventilation",
        "ventilation",
        "intubation"
    ],

    "blood_transfusion": [
        "transfusion",
        "blood transfusion"
    ]
}
PROCEDURE_GROUPS = {}

for procedure, keywords in PROCEDURE_KEYWORDS.items():

    codes = []

    for keyword in keywords:

        result = d_icd_procedures[
            d_icd_procedures["long_title"]
            .str.contains(keyword, case=False, na=False)
        ]

        codes.extend(result["icd_code"].tolist())

    PROCEDURE_GROUPS[procedure] = sorted(set(codes))


with open(MAPPING_DIR / "procedure_groups.json", "w") as f:
    json.dump(PROCEDURE_GROUPS, f, indent=4)