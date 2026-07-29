import pandas as pd
from tables import load_data

data = load_data()

hcpcs = data["hcpcsevents"].copy()
hcpcs["chartdate"] = pd.to_datetime(
    hcpcs["chartdate"],
    errors="coerce"
)

features = []

grouped = hcpcs.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # Nombre de HCPCS
    row["nb_hcpcs"] = group["hcpcs_cd"].nunique()

    # HCPCS principal
    primary = group.sort_values("seq_num").iloc[0]

    row["primary_hcpcs"] = primary["hcpcs_cd"]

    # Premier HCPCS
    row["hcpcs_time"] = group["chartdate"].min()

    features.append(row)

hcpcs_features = pd.DataFrame(features)
hcpcs_features.to_csv(
    "data/features/hcpcs_features.csv",
    index=False
)