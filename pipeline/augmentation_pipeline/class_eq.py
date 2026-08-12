import pandas as pd
import numpy as np

from imblearn.over_sampling import SMOTE
from sklearn.neighbors import NearestNeighbors


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "artifacts/final_data.csv"
OUTPUT_FILE = "data/processed/final_data_equilibre.csv"

TARGET = "clinical_event"
TIME_TARGET = "clinical_event_time"

ID_COLUMNS = [
    "subject_id",
    "hadm_id"
]

NON_FEATURE_COLUMNS = [
    "subject_id",
    "hadm_id",
    "clinical_event",
    "clinical_event_time",
    "source"
]

RANDOM_STATE = 42


# ============================================================
# 1. CHARGEMENT
# ============================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 70)
print("DONNÉES ORIGINALES")
print("=" * 70)

print("Shape :", df.shape)
print("Nombre de colonnes :", len(df.columns))


# ============================================================
# 2. VÉRIFICATIONS
# ============================================================

required_columns = [
    TARGET,
    TIME_TARGET,
    "subject_id",
    "hadm_id"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes : {missing_columns}"
    )


# ============================================================
# 3. CONVERSION DE clinical_event_time
# ============================================================
#
# On transforme temporairement la date en secondes.
# Cela permet l'interpolation numérique.
#
# Si clinical_event_time est déjà numérique,
# on la conserve telle quelle.
# ============================================================

time_is_datetime = False

if not pd.api.types.is_numeric_dtype(
    df[TIME_TARGET]
):

    df[TIME_TARGET] = pd.to_datetime(
        df[TIME_TARGET],
        errors="coerce"
    )

    time_is_datetime = True


# Vérification des valeurs manquantes de la cible temporelle

if df[TIME_TARGET].isnull().any():

    n_missing = df[TIME_TARGET].isnull().sum()

    raise ValueError(
        f"{n_missing} valeurs manquantes existent déjà dans "
        f"{TIME_TARGET} avant SMOTE."
    )


# ============================================================
# 4. DISTRIBUTION AVANT SMOTE
# ============================================================

print("\n" + "=" * 70)
print("DISTRIBUTION AVANT SMOTE")
print("=" * 70)

print(
    df[TARGET].value_counts()
)


# ============================================================
# 5. CONSTRUCTION DE X ET y
# ============================================================

feature_columns = [
    col
    for col in df.columns
    if col not in NON_FEATURE_COLUMNS
]

X = df[feature_columns].copy()
y = df[TARGET].copy()


print("\n" + "=" * 70)
print("FEATURES SMOTE")
print("=" * 70)

print("Nombre de features :", len(feature_columns))

for i, col in enumerate(feature_columns):
    print(f"{i:2d} : {col}")


# ============================================================
# 6. VÉRIFICATION NUMÉRIQUE
# ============================================================

non_numeric = X.select_dtypes(
    exclude=[np.number]
).columns.tolist()

if non_numeric:

    raise ValueError(
        "\nLes colonnes suivantes ne sont pas numériques :\n"
        f"{non_numeric}\n\n"
        "Elles doivent être encodées avant SMOTE."
    )

print("\nOK : toutes les features sont numériques.")


# ============================================================
# 7. VALEURS MANQUANTES
# ============================================================

missing_values = X.isnull().sum()

missing_values = missing_values[
    missing_values > 0
]

if len(missing_values) > 0:

    print("\nValeurs manquantes :")
    print(missing_values)

    raise ValueError(
        "Des valeurs manquantes existent dans les features."
    )

print("OK : aucune valeur manquante.")


# ============================================================
# 8. PARAMÈTRE SMOTE
# ============================================================

class_counts = y.value_counts()

min_class_count = class_counts.min()

if min_class_count < 2:

    raise ValueError(
        "Une classe possède moins de 2 observations."
    )

k_neighbors = min(
    5,
    min_class_count - 1
)

print("\n" + "=" * 70)
print("PARAMÈTRES SMOTE")
print("=" * 70)

print("Classe minoritaire :", min_class_count)
print("k_neighbors        :", k_neighbors)


# ============================================================
# 9. SMOTE
# ============================================================

smote = SMOTE(
    random_state=RANDOM_STATE,
    k_neighbors=k_neighbors
)

X_resampled, y_resampled = smote.fit_resample(
    X,
    y
)


# ============================================================
# 10. RÉCUPÉRER LES NOUVELLES OBSERVATIONS
# ============================================================

n_original = len(df)

n_final = len(X_resampled)

n_synthetic = n_final - n_original

print("\n" + "=" * 70)
print("AUGMENTATION")
print("=" * 70)

print("Observations originales :", n_original)
print("Observations finales    :", n_final)
print("Observations synthétiques :", n_synthetic)


# ============================================================
# 11. CONVERSION DES DATES EN VALEUR NUMÉRIQUE
# ============================================================

if time_is_datetime:

    time_numeric = (
        df[TIME_TARGET]
        .astype("int64")
        / 10**9
    ).values

else:

    time_numeric = df[TIME_TARGET].astype(float).values


# ============================================================
# 12. IDENTIFIER LES VOISINS DES NOUVELLES OBSERVATIONS
# ============================================================
#
# SMOTE crée les nouvelles observations entre des observations
# existantes.
#
# Pour chaque observation synthétique, on cherche les deux
# observations originales les plus proches dans X.
# ============================================================

X_original = X.values.astype(float)

X_synthetic = X_resampled[
    n_original:
].astype(float)


# ------------------------------------------------------------
# Recherche des voisins
# ------------------------------------------------------------

neighbor_model = NearestNeighbors(
    n_neighbors=2
)

neighbor_model.fit(X_original)

distances, indices = neighbor_model.kneighbors(
    X_synthetic
)


# ============================================================
# 13. ESTIMATION DE clinical_event_time
# ============================================================
#
# On utilise les deux voisins les plus proches.
#
# Les poids sont inversement proportionnels à la distance.
#
# Ainsi, une observation proche d'un voisin aura davantage
# d'influence sur son clinical_event_time.
# ============================================================

synthetic_times = []

for i in range(len(X_synthetic)):

    d1 = distances[i, 0]
    d2 = distances[i, 1]

    idx1 = indices[i, 0]
    idx2 = indices[i, 1]

    t1 = time_numeric[idx1]
    t2 = time_numeric[idx2]

    # Cas où la nouvelle observation est exactement
    # sur un voisin.
    if d1 == 0:

        estimated_time = t1

    else:

        w1 = 1 / d1
        w2 = 1 / d2

        estimated_time = (
            w1 * t1 +
            w2 * t2
        ) / (
            w1 + w2
        )

    synthetic_times.append(
        estimated_time
    )


synthetic_times = np.array(
    synthetic_times
)


# ============================================================
# 14. RECONVERSION DES DATES
# ============================================================

if time_is_datetime:

    synthetic_times = pd.to_datetime(
        synthetic_times,
        unit="s"
    )


# ============================================================
# 15. DATAFRAME DES DONNÉES ORIGINALES
# ============================================================

df_original = df.copy()

df_original["source"] = "real"


# ============================================================
# 16. DATAFRAME DES DONNÉES SYNTHÉTIQUES
# ============================================================

df_synthetic = pd.DataFrame(
    X_synthetic,
    columns=feature_columns
)

df_synthetic[TARGET] = y_resampled[
    n_original:
]

df_synthetic[TIME_TARGET] = synthetic_times


# ============================================================
# 17. NOUVEAUX IDENTIFIANTS
# ============================================================

df_synthetic["subject_id"] = [
    f"SYN_SUBJ_{i:06d}"
    for i in range(
        len(df_synthetic)
    )
]

df_synthetic["hadm_id"] = [
    f"SYN_HADM_{i:06d}"
    for i in range(
        len(df_synthetic)
    )
]

df_synthetic["source"] = "smote"


# ============================================================
# 18. MERGE ORIGINAL + SYNTHÉTIQUE
# ============================================================

df_final = pd.concat(
    [
        df_original,
        df_synthetic
    ],
    ignore_index=True
)


# ============================================================
# 19. ORDRE ORIGINAL DES COLONNES
# ============================================================

df_final = df_final[
    df.columns
]


# ============================================================
# 20. VÉRIFICATION CLINICAL_EVENT_TIME
# ============================================================

missing_time = (
    df_final[TIME_TARGET]
    .isnull()
    .sum()
)

if missing_time > 0:

    raise ValueError(
        f"Il reste {missing_time} valeurs manquantes "
        f"dans {TIME_TARGET}."
    )


# ============================================================
# 21. DISTRIBUTION APRÈS SMOTE
# ============================================================

print("\n" + "=" * 70)
print("DISTRIBUTION APRÈS SMOTE")
print("=" * 70)

print(
    df_final[TARGET].value_counts()
)


# ============================================================
# 22. VÉRIFICATION FINALE
# ============================================================

print("\n" + "=" * 70)
print("VÉRIFICATION FINALE")
print("=" * 70)

print(
    "Shape finale :",
    df_final.shape
)

print(
    "Nombre de colonnes :",
    len(df_final.columns)
)

print(
    "Valeurs manquantes :",
    df_final.isnull().sum().sum()
)

print(
    "clinical_event_time manquantes :",
    df_final[TIME_TARGET].isnull().sum()
)

print(
    "\nSources :"
)

print(
    df_final["source"].value_counts()
)


# ============================================================
# 23. SAUVEGARDE
# ============================================================

df_final.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n" + "=" * 70)
print("SMOTE TERMINÉ")
print("=" * 70)

print(
    "Fichier sauvegardé :",
    OUTPUT_FILE
)

print(
    "Shape :",
    df_final.shape
)