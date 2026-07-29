import pandas as pd
from functools import reduce



patient_features = pd.read_csv("data/features/patients_features.csv")

diagnosis_features = pd.read_csv("data/features/diagnosis_features.csv")

procedure_features = pd.read_csv("data/features/procedure_features.csv")

prescription_features = pd.read_csv("data/features/prescription_features.csv")

emar_features = pd.read_csv("data/features/emar_features.csv")

transfer_features = pd.read_csv("data/features/transfer_features.csv")

service_features = pd.read_csv("data/features/service_features.csv")

labevent_features = pd.read_csv("data/features/labevent_features.csv")

hcpcs_features = pd.read_csv("data/features/hcpcs_features.csv")


# Fusion

tables = [

    diagnosis_features,

    procedure_features,

    prescription_features,

    emar_features,

    transfer_features,

    service_features,

    labevent_features,

    hcpcs_features

]

hospital_features = reduce(

    lambda left, right:

    pd.merge(

        left,

        right,

        on=["subject_id", "hadm_id"],

        how="outer"

    ),

    tables

)

# ==========================
# Ajout des informations patient
# ==========================

hospital_features = hospital_features.merge(

    patient_features,

    on="subject_id",

    how="left"

)

# ==========================
# Remplissage des valeurs manquantes
# ==========================

numeric_columns = hospital_features.select_dtypes(
    include="number"
).columns

hospital_features[numeric_columns] = hospital_features[
    numeric_columns
].fillna(0)

object_columns = hospital_features.select_dtypes(
    include="object"
).columns

hospital_features[object_columns] = hospital_features[
    object_columns
].fillna("Unknown")

# print(hospital_features.head())

# print(hospital_features.info())

# print(hospital_features.shape)

# Sauvegarde

# hospital_features.to_csv(
#     "data/features/hospital_features.csv",
#     index=False
# )
