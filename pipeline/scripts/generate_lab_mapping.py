import json
from pathlib import Path

from tables import load_data

BASE_DIR = Path(__file__).resolve().parent
MAPPING_DIR = BASE_DIR / "mapping"
MAPPING_DIR.mkdir(exist_ok=True)


data = load_data()

d_labitems = data["d_labitems"]



LAB_KEYWORDS = {

    "renal_function": [
        "creatinine",
        "urea nitrogen",
        "bun"
    ],

    "electrolytes": [
        "sodium",
        "potassium",
        "chloride",
        "bicarbonate",
        "calcium",
        "magnesium",
        "phosphate"
    ],

    "hematology": [
        "hemoglobin",
        "hematocrit",
        "platelet",
        "white blood cell",
        "red blood cell"
    ],

    "coagulation": [
        "prothrombin time",
        "pt",
        "inr",
        "partial thromboplastin",
        "ptt"
    ],

    "liver_function": [
        "bilirubin",
        "albumin",
        "alanine aminotransferase",
        "alt",
        "aspartate aminotransferase",
        "ast",
        "alkaline phosphatase"
    ],

    "infection": [
        "lactate",
        "c-reactive protein",
        "procalcitonin"
    ],

    "metabolism": [
        "glucose"
    ]
}


LAB_GROUPS = {}

for group, keywords in LAB_KEYWORDS.items():

    ids = []

    for keyword in keywords:

        result = d_labitems[
            d_labitems["label"]
            .str.contains(keyword, case=False, na=False)
        ]

        ids.extend(result["itemid"].tolist())

    LAB_GROUPS[group] = sorted(set(ids))



for group, ids in LAB_GROUPS.items():

    print(f"{group}: {len(ids)} tests")



BASE_DIR = Path(__file__).resolve().parent.parent

mapping_dir = BASE_DIR / "mapping"

mapping_dir.mkdir(exist_ok=True)

with open(mapping_dir / "lab_groups.json", "w") as f:

    json.dump(LAB_GROUPS, f, indent=4)