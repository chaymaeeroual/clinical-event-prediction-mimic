import pandas as pd

from tables import tables_cleaning

data = tables_cleaning()
transfers = data["transfers_cleann"].copy()

transfers["intime"] = pd.to_datetime(transfers["intime"])
transfers["outtime"] = pd.to_datetime(transfers["outtime"])


ICU_KEYWORDS = [
    "icu",
    "micu",
    "sicu",
    "ccu",
    "csru",
    "tsicu",
    "nicu",
    "picu"
]


features = []

grouped = transfers.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id
    # Nombre de transferts
    row["nb_transfers"] = len(group)
    # Première unité
    first = group.sort_values("intime").iloc[0]
    row["first_careunit"] = first["careunit"]
    # Dernière unité
    last = group.sort_values("outtime").iloc[-1]
    row["last_careunit"] = last["careunit"]
    # Durée de chaque transfert
    duration = (
        group["outtime"] - group["intime"]
    ).dt.total_seconds() / 86400
    duration = duration.fillna(0)
    row["total_transfer_duration"] = duration.sum()
    # ICU
    icu = group[
        group["careunit"]
        .fillna("")
        .str.lower()
        .apply(
            lambda x: any(k in x for k in ICU_KEYWORDS)
        )
    ]

    row["icu_transfer"] = int(len(icu) > 0)

    if len(icu):

        icu_duration = (
            icu["outtime"] - icu["intime"]
        ).dt.total_seconds() / 86400

        row["icu_length_of_stay"] = icu_duration.fillna(0).sum()

    else:

        row["icu_length_of_stay"] = 0

    features.append(row)
# DataFrame final
transfer_features = pd.DataFrame(features)
transfer_features.to_csv(
    "data/features/transfer_features.csv",
    index=False
)

# print(transfer_features.head())

# print(transfer_features.info())