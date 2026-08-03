import pandas as pd

from tables import tables_cleaning

# =====================================
# Chargement des données
# =====================================

data = tables_cleaning()

emar = data["emar_cleann"].copy()

# =====================================
# Prétraitement
# =====================================

emar["charttime"] = pd.to_datetime(
    emar["charttime"],
    errors="coerce"
)

# =====================================
# Création des features
# =====================================

features = []

grouped = emar.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # Nombre d'administrations
    row["nb_medication_administrations"] = len(group)

    # Première administration
    row["first_administration_time"] = group["charttime"].min()

    # Dernière administration
    row["last_administration_time"] = group["charttime"].max()

    features.append(row)

# =====================================
# DataFrame final
# =====================================

emar_features = pd.DataFrame(features)

emar_features.to_csv(
    "data/features/emar_features.csv",
    index=False
)