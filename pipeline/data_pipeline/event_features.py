import pandas as pd

# ==========================
# Chargement des données
# ==========================

hospital_features = pd.read_csv(
    "data/features/hospital_features.csv"
)

events = pd.read_csv(
    "data/events/events.csv"
)

events["clinical_event_time"] = pd.to_datetime(
    events["clinical_event_time"]
)

# ==========================
# Fusion
# ==========================

dataset = hospital_features.merge(
    events,
    on=["subject_id", "hadm_id"],
    how="inner"
)

# ==========================
# Tri chronologique
# ==========================

dataset = dataset.sort_values(
    ["subject_id", "hadm_id", "clinical_event_time"]
).reset_index(drop=True)

# ==========================
# Vérifications
# ==========================

print(dataset.head())

print("\nShape :", dataset.shape)

print("\nEvents :")
print(dataset["clinical_event"].value_counts())

# ==========================
# Sauvegarde
# ==========================

dataset.to_csv(
    "data/clinical_dataset.csv",
    index=False
)