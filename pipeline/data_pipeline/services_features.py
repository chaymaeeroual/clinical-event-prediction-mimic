import pandas as pd
from tables import load_data

data = load_data()
services = data["services"].copy()
services["transfertime"] = pd.to_datetime(
    services["transfertime"],
    errors="coerce"
)

features = []

grouped = services.groupby(["subject_id", "hadm_id"])

for (subject_id, hadm_id), group in grouped:

    row = {}

    row["subject_id"] = subject_id
    row["hadm_id"] = hadm_id

    # nb_service_diff
    row["nb_service_diff"] = group["curr_service"].nunique()

    # first service
    first = group.sort_values("transfertime").iloc[0]
    row["first_service"] = first["curr_service"]

    # last service
    last = group.sort_values("transfertime").iloc[-1]
    row["last_service"] = last["curr_service"]

    features.append(row)



service_features = pd.DataFrame(features)
service_features.to_csv(
    "data/features/service_features.csv",
    index=False
)

# print(service_features.head())
# print(service_features.info())