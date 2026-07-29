import pandas as pd

from tables import tables_cleaning

data = tables_cleaning()
transfers = data["transfers_cleann"].copy()

transfers["intime"] = pd.to_datetime(transfers["intime"])
transfers["outtime"] = pd.to_datetime(transfers["outtime"])

features = []

grouped = transfers.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # Nombre de transferts
    row["nb_transfers"] = len(group)

    # Première unité de soins
    first = group.sort_values("intime").iloc[0]
    row["first_careunit"] = first["careunit"]

    # Dernière unité de soins (ignorer discharge et careunit vide)
    valid_last = (
        group[
            (group["eventtype"] != "discharge") &
            (group["careunit"].notna())
        ]
        .sort_values("outtime")
    )

    if not valid_last.empty:
        row["last_careunit"] = valid_last.iloc[-1]["careunit"]
    else:
        row["last_careunit"] = pd.NA

    # Durée totale des transferts (jours)
    duration = (
        group["outtime"] - group["intime"]
    ).dt.total_seconds() / 86400

    row["total_transfer_duration"] = duration.fillna(0).sum()

    features.append(row)

# DataFrame final
transfer_features = pd.DataFrame(features)

transfer_features.to_csv(
    "data/features/transfer_features.csv",
    index=False
)

# print(transfer_features.head())
# print(transfer_features.info())

# print("\nEvent types :")
# print(transfers["eventtype"].value_counts(dropna=False))