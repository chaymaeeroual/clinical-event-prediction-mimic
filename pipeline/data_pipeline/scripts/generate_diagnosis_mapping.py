import json
from pathlib import Path

from tables import load_data

data = load_data()
d_icd_diagnoses = data["d_icd_diagnoses"]



# Définition des mots-clés


CHRONIC_KEYWORDS = {
    "diabetes_mellitus": [
        "diabetes mellitus",
        "type 1 diabetes",
        "type 2 diabetes"
    ],

    "hypertension": [
        "hypertension",
        "hypertensive"
    ],

    "heart_failure": [
        "heart failure",
        "congestive heart failure"
    ],

    "ischemic_heart_disease": [
        "coronary artery disease",
        "ischemic heart disease",
        "angina",
        "myocardial infarction"
    ],

    "cerebrovascular_disease": [
        "stroke",
        "cerebral infarction",
        "cerebrovascular disease"
    ],

    "chronic_kidney_disease": [
        "chronic kidney disease",
        "chronic renal failure",
        "end stage renal disease"
    ],

    "copd": [
        "chronic obstructive pulmonary disease",
        "chronic airway obstruction",
        "obstructive chronic bronchitis",
        "copd"
    ],

    "asthma": [
        "asthma"
    ],

    "chronic_liver_disease": [
        "cirrhosis",
        "chronic hepatitis",
        "liver disease",
        "hepatic failure"
    ],

    "cancer": [
        "malignant neoplasm",
        "leukemia",
        "lymphoma"
    ],

    "hyperlipidemia": [
        "hyperlipidemia",
        "hypercholesterolemia",
        "dyslipidemia"
    ],

    "alzheimer_disease": [
        "alzheimer"
    ],

    "parkinson_disease": [
        "parkinson"
    ],

    "osteoporosis": [
        "osteoporosis"
    ],

    "inflammatory_bowel_disease": [
        "crohn",
        "ulcerative colitis"
    ]
}

# Construction du dictionnaire


CHRONIC_DISEASES = {}

for disease, keywords in CHRONIC_KEYWORDS.items():

    codes = []

    for keyword in keywords:

        result = d_icd_diagnoses[
            d_icd_diagnoses["long_title"].str.contains(
                keyword,
                case=False,
                na=False
            )
        ]

        codes.extend(result["icd_code"].tolist())

    CHRONIC_DISEASES[disease] = sorted(set(codes))


BASE_DIR = Path(__file__).resolve().parent.parent
MAPPING_DIR = BASE_DIR / "mapping"

MAPPING_DIR.mkdir(exist_ok=True)

with open(MAPPING_DIR / "chronic_diseases.json", "w") as f:
    json.dump(CHRONIC_DISEASES, f, indent=4)

print("\nDictionnaire enregistré dans :")
print(MAPPING_DIR / "chronic_diseases.json")