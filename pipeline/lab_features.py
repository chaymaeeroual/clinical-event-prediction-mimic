import json
from pathlib import Path

import pandas as pd

from tables import load_data

# =====================================
# Chargement des données
# =====================================

data = load_data()

labevents = data["labevents"].copy()

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "mapping" / "lab_groups.json", "r") as f:
    LAB_GROUPS = json.load(f)

# =====================================
# Prétraitement
# =====================================

labevents["flag"] = labevents["flag"].fillna("")

labevents["priority"] = (
    labevents["priority"]
    .fillna("")
    .str.lower()
)

# =====================================
# Création des features
# =====================================

features = []

grouped = labevents.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # ----------------------------
    # Nombre total de tests
    # ----------------------------

    row["nb_lab_events"] = len(group)

    # ----------------------------
    # Résultats anormaux
    # ----------------------------

    row["nb_abnormal_results"] = group["flag"].ne("").sum()
    row["lab_time"] = group["charttime"].min()

    # ----------------------------
    # Tests urgents
    # ----------------------------

    row["nb_priority_tests"] = group["priority"].isin(
        ["stat", "urgent", "asap"]
    ).sum()

    # ----------------------------
    # Groupes de laboratoires
    # ----------------------------

    for group_name, itemids in LAB_GROUPS.items():

        row[f"nb_{group_name}_tests"] = (
            group["itemid"]
            .isin(itemids)
            .sum()
        )

    features.append(row)

# =====================================
# DataFrame final
# =====================================

labevent_features = pd.DataFrame(features)

labevent_features.to_csv(
    "data/features/labevent_features.csv",
    index=False
)