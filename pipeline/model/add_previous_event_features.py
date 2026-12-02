from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42

GROUP_COLUMN = "hadm_id"
EVENT_COLUMN = "clinical_event"
TIME_COLUMN = "clinical_event_time"
ORDER_COLUMN = "event_order"

NO_PREVIOUS_EVENT = -1
NO_PREVIOUS_TIME = 0.0


# =============================================================================
# COLONNES À EXCLURE DES FEATURES CLASSIQUES
# =============================================================================

FUTURE_RISK_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "lab_time",
]

CLASSICAL_METADATA_COLUMNS = [
    "sequence_id",
    "source",
    "timestep",
    "sequence_length",
]


# =============================================================================
# FEATURES HISTORIQUES
# =============================================================================

PREVIOUS_FEATURES = [
    "previous_clinical_event",
    "has_previous_event",
    "time_since_previous_event",
]


# =============================================================================
# PATHS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"


# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------

TRAIN_PATH = (
    DATA_DIR
    / "processed"
    / "final_data_equilibre.csv"
)

VALIDATION_PATH = (
    DATA_DIR
    / "processed_validation_test"
    / "validation_preprocessed.csv"
)

TEST_PATH = (
    DATA_DIR
    / "processed_validation_test"
    / "test_preprocessed.csv"
)


# -----------------------------------------------------------------------------
# OUTPUT
# -----------------------------------------------------------------------------

OUTPUT_DIR = DATA_DIR / "model_ready"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_OUTPUT = (
    OUTPUT_DIR
    / "train_classical.csv"
)

VALIDATION_OUTPUT = (
    OUTPUT_DIR
    / "validation_classical.csv"
)

TEST_OUTPUT = (
    OUTPUT_DIR
    / "test_classical.csv"
)


# =============================================================================
# PRINT HEADER
# =============================================================================

def print_header(title):

    print("\n")
    print("=" * 80)
    print(title)
    print("=" * 80)


# =============================================================================
# LOAD
# =============================================================================

def load_dataset(path, dataset_name):

    print_header(f"LOAD {dataset_name}")

    if not path.exists():

        raise FileNotFoundError(
            f"\nFichier introuvable :\n{path}"
        )

    df = pd.read_csv(path)

    print(f"✓ Dataset chargé : {path}")
    print(f"Shape : {df.shape}")

    return df


# =============================================================================
# CHECK REQUIRED COLUMNS
# =============================================================================

def check_required_columns(df, dataset_name):

    print_header(
        f"CHECK REQUIRED COLUMNS - {dataset_name}"
    )

    required_columns = [
        "subject_id",
        "hadm_id",
        EVENT_COLUMN,
        TIME_COLUMN,
        ORDER_COLUMN,
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"\n{dataset_name} : colonnes manquantes :\n"
            f"{missing}"
        )

    print("✓ Toutes les colonnes obligatoires sont présentes.")


# =============================================================================
# PREPARE CLINICAL EVENT TIME
# =============================================================================

def prepare_time_column(df, dataset_name):

    print_header(
        f"PREPARE EVENT TIME - {dataset_name}"
    )

    df = df.copy()

    # -------------------------------------------------------------------------
    # Conversion numérique
    # -------------------------------------------------------------------------

    numeric_time = pd.to_numeric(
        df[TIME_COLUMN],
        errors="coerce"
    )

    if numeric_time.isna().any():

        count = int(numeric_time.isna().sum())

        raise ValueError(
            f"{dataset_name} contient {count} "
            f"valeurs invalides dans {TIME_COLUMN}."
        )

    values = numeric_time.to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(values).all():

        raise ValueError(
            f"{TIME_COLUMN} contient NaN ou Inf."
        )

    # -------------------------------------------------------------------------
    # IMPORTANT
    # -------------------------------------------------------------------------
    # L'unité validée est la SECONDE.
    #
    # On ne convertit PAS /1000
    # On ne convertit PAS /60
    # On ne convertit PAS /3600
    # -------------------------------------------------------------------------

    df["_event_time_numeric"] = numeric_time.astype(
        np.float64
    )

    print("✓ clinical_event_time = secondes Unix")

    print(
        f"Min      : {df['_event_time_numeric'].min():.2f}"
    )

    print(
        f"Médiane  : {df['_event_time_numeric'].median():.2f}"
    )

    print(
        f"Max      : {df['_event_time_numeric'].max():.2f}"
    )

    return df


# =============================================================================
# SORT CHRONOLOGICALLY
# =============================================================================

def sort_chronologically(df, dataset_name):

    print_header(
        f"SORT CHRONOLOGICALLY - {dataset_name}"
    )

    df = df.copy()

    # =========================================================================
    # IMPORTANT
    # =========================================================================
    #
    # La vraie chronologie est :
    #
    #     hadm_id
    #          ↓
    #     clinical_event_time
    #          ↓
    #     event_order seulement en cas d'égalité
    #
    # Pourquoi ?
    #
    # Les données synthétiques peuvent avoir un event_order qui ne correspond
    # plus à l'ordre numérique des timestamps.
    #
    # =========================================================================

    df = df.sort_values(
        by=[
            GROUP_COLUMN,
            "_event_time_numeric",
            ORDER_COLUMN,
        ],
        kind="mergesort"
    ).reset_index(drop=True)

    print(
        "✓ Tri effectué selon :"
    )

    print(
        "  1. hadm_id"
    )

    print(
        "  2. clinical_event_time"
    )

    print(
        "  3. event_order en cas d'égalité"
    )

    # =========================================================================
    # Vérification
    # =========================================================================

    negative_count = 0

    for _, group in df.groupby(
        GROUP_COLUMN,
        sort=False
    ):

        times = group[
            "_event_time_numeric"
        ].to_numpy(
            dtype=np.float64
        )

        if len(times) > 1:

            differences = np.diff(times)

            negative_count += int(
                (differences < 0).sum()
            )

    if negative_count > 0:

        raise ValueError(
            f"Chronologie invalide : "
            f"{negative_count} différences négatives."
        )

    print(
        "✓ Chronologie valide dans tous les hadm_id."
    )

    return df


# =============================================================================
# CREATE PREVIOUS EVENT FEATURES
# =============================================================================

def create_previous_event_features(
    df,
    dataset_name
):

    print_header(
        f"CREATE PREVIOUS FEATURES - {dataset_name}"
    )

    df = df.copy()

    # =========================================================================
    # previous_clinical_event
    # =========================================================================

    previous_event = (
        df
        .groupby(
            GROUP_COLUMN,
            sort=False
        )[EVENT_COLUMN]
        .shift(1)
    )

    # =========================================================================
    # has_previous_event
    # =========================================================================

    df["has_previous_event"] = (
        previous_event
        .notna()
        .astype(np.int8)
    )

    # =========================================================================
    # previous_clinical_event
    # =========================================================================

    df["previous_clinical_event"] = (
        previous_event
        .fillna(NO_PREVIOUS_EVENT)
    )

    df["previous_clinical_event"] = (
        pd.to_numeric(
            df["previous_clinical_event"],
            errors="raise"
        )
        .astype(np.int64)
    )

    # =========================================================================
    # previous timestamp
    # =========================================================================

    previous_time = (
        df
        .groupby(
            GROUP_COLUMN,
            sort=False
        )["_event_time_numeric"]
        .shift(1)
    )

    # =========================================================================
    # time_since_previous_event
    # =========================================================================

    df["time_since_previous_event"] = (
        df["_event_time_numeric"]
        - previous_time
    )

    df["time_since_previous_event"] = (
        df["time_since_previous_event"]
        .fillna(NO_PREVIOUS_TIME)
        .astype(np.float64)
    )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    if (
        df["time_since_previous_event"] < 0
    ).any():

        raise ValueError(
            "ERREUR : time_since_previous_event négatif."
        )

    if not np.isfinite(
        df[
            "time_since_previous_event"
        ].to_numpy(dtype=np.float64)
    ).all():

        raise ValueError(
            "time_since_previous_event contient "
            "NaN ou Inf."
        )

    print(
        "✓ previous_clinical_event créé"
    )

    print(
        "✓ has_previous_event créé"
    )

    print(
        "✓ time_since_previous_event créé"
    )

    # =========================================================================
    # STATISTIQUES
    # =========================================================================

    print("\nDistribution previous_clinical_event :")

    print(
        df[
            "previous_clinical_event"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nDistribution has_previous_event :")

    print(
        df[
            "has_previous_event"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print(
        "\nStatistiques time_since_previous_event :"
    )

    print(
        f"Min      : "
        f"{df['time_since_previous_event'].min():.2f} sec"
    )

    print(
        f"Médiane  : "
        f"{df['time_since_previous_event'].median():.2f} sec"
    )

    print(
        f"Max      : "
        f"{df['time_since_previous_event'].max():.2f} sec"
    )

    print(
        f"Moyenne  : "
        f"{df['time_since_previous_event'].mean():.2f} sec"
    )

    return df


# =============================================================================
# REMOVE FUTURE RISK COLUMNS
# =============================================================================

def remove_future_risk_features(
    df,
    dataset_name
):

    print_header(
        f"REMOVE FUTURE-RISK COLUMNS - {dataset_name}"
    )

    df = df.copy()

    existing = [
        column
        for column in FUTURE_RISK_COLUMNS
        if column in df.columns
    ]

    for column in existing:

        print(
            f"✓ Suppression : {column}"
        )

    df = df.drop(
        columns=existing
    )

    print(
        f"✓ {len(existing)} colonnes supprimées."
    )

    return df


# =============================================================================
# REMOVE SEQUENCE METADATA
# =============================================================================

def remove_classical_metadata(
    df,
    dataset_name
):

    print_header(
        f"REMOVE SEQUENCE METADATA - {dataset_name}"
    )

    df = df.copy()

    existing = [
        column
        for column in CLASSICAL_METADATA_COLUMNS
        if column in df.columns
    ]

    for column in existing:

        print(
            f"✓ Suppression : {column}"
        )

    df = df.drop(
        columns=existing
    )

    print(
        f"✓ {len(existing)} métadonnées supprimées."
    )

    return df


# =============================================================================
# VALIDATE PREVIOUS FEATURES
# =============================================================================

def validate_previous_features(
    df,
    dataset_name
):

    print_header(
        f"VALIDATE PREVIOUS FEATURES - {dataset_name}"
    )

    missing = [
        column
        for column in PREVIOUS_FEATURES
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Features historiques manquantes : {missing}"
        )

    # =========================================================================
    # NaN
    # =========================================================================

    nan_counts = (
        df[
            PREVIOUS_FEATURES
        ]
        .isna()
        .sum()
    )

    if nan_counts.sum() > 0:

        raise ValueError(
            f"NaN dans les features historiques :\n"
            f"{nan_counts[nan_counts > 0]}"
        )

    # =========================================================================
    # has_previous_event
    # =========================================================================

    unique_values = set(
        df[
            "has_previous_event"
        ].unique()
    )

    if not unique_values.issubset({0, 1}):

        raise ValueError(
            "has_previous_event doit contenir "
            "uniquement 0 et 1."
        )

    # =========================================================================
    # Cohérence
    # =========================================================================

    invalid_1 = (
        (
            df["previous_clinical_event"]
            == NO_PREVIOUS_EVENT
        )
        &
        (
            df["has_previous_event"] != 0
        )
    )

    invalid_2 = (
        (
            df["previous_clinical_event"]
            != NO_PREVIOUS_EVENT
        )
        &
        (
            df["has_previous_event"] != 1
        )
    )

    if invalid_1.any() or invalid_2.any():

        raise ValueError(
            "Incohérence previous_clinical_event / "
            "has_previous_event."
        )

    # =========================================================================
    # Premier événement de chaque hospitalisation
    # =========================================================================

    first_rows = (
        df
        .groupby(
            GROUP_COLUMN,
            sort=False
        )
        .head(1)
    )

    if not (
        first_rows[
            "previous_clinical_event"
        ]
        == NO_PREVIOUS_EVENT
    ).all():

        raise ValueError(
            "Premier événement : "
            "previous_clinical_event doit être -1."
        )

    if not (
        first_rows[
            "has_previous_event"
        ]
        == 0
    ).all():

        raise ValueError(
            "Premier événement : "
            "has_previous_event doit être 0."
        )

    if not (
        first_rows[
            "time_since_previous_event"
        ]
        == 0
    ).all():

        raise ValueError(
            "Premier événement : "
            "time_since_previous_event doit être 0."
        )

    print(
        "✓ previous_clinical_event cohérent"
    )

    print(
        "✓ has_previous_event cohérent"
    )

    print(
        "✓ time_since_previous_event cohérent"
    )

    print(
        "✓ Premiers événements cohérents"
    )


# =============================================================================
# CHECK TEMPORAL UNIT
# =============================================================================

def validate_time_unit(
    df,
    dataset_name
):

    print_header(
        f"VALIDATE TIME UNIT - {dataset_name}"
    )

    values = df[
        "_event_time_numeric"
    ].to_numpy(
        dtype=np.float64
    )

    print(
        "Unité utilisée : SECONDES"
    )

    print(
        f"Min timestamp : {values.min():.2f}"
    )

    print(
        f"Médiane       : {np.median(values):.2f}"
    )

    print(
        f"Max timestamp : {values.max():.2f}"
    )

    # -------------------------------------------------------------------------
    # Vérification informative
    # -------------------------------------------------------------------------

    dates = pd.to_datetime(
        values,
        unit="s",
        errors="coerce"
    )

    print(
        f"Date minimale : {dates.min()}"
    )

    print(
        f"Date maximale : {dates.max()}"
    )

    # -------------------------------------------------------------------------
    # IMPORTANT :
    # On ne modifie aucune valeur.
    # -------------------------------------------------------------------------

    print(
        "✓ Aucune conversion d'unité effectuée."
    )


# =============================================================================
# FINAL VALIDATION
# =============================================================================

def validate_final_dataset(
    df,
    dataset_name
):

    print_header(
        f"FINAL VALIDATION - {dataset_name}"
    )

    # =========================================================================
    # NaN
    # =========================================================================

    nan_total = int(
        df.isna().sum().sum()
    )

    if nan_total > 0:

        print(
            df.isna()
            .sum()
            .loc[
                lambda x: x > 0
            ]
        )

        raise ValueError(
            f"{nan_total} NaN détectés."
        )

    print(
        "✓ Aucun NaN"
    )

    # =========================================================================
    # Colonnes interdites
    # =========================================================================

    remaining_future = [
        column
        for column in FUTURE_RISK_COLUMNS
        if column in df.columns
    ]

    if remaining_future:

        raise ValueError(
            f"Colonnes futures encore présentes : "
            f"{remaining_future}"
        )

    print(
        "✓ Colonnes futures supprimées"
    )

    remaining_metadata = [
        column
        for column in CLASSICAL_METADATA_COLUMNS
        if column in df.columns
    ]

    if remaining_metadata:

        raise ValueError(
            f"Métadonnées encore présentes : "
            f"{remaining_metadata}"
        )

    print(
        "✓ Métadonnées de séquence supprimées"
    )

    # =========================================================================
    # Colonnes obligatoires
    # =========================================================================

    required = [
        "subject_id",
        "hadm_id",
        "clinical_event",
        "clinical_event_time",
        "event_order",
        "previous_clinical_event",
        "has_previous_event",
        "time_since_previous_event",
    ]

    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Colonnes obligatoires manquantes : {missing}"
        )

    print(
        "✓ Colonnes temporelles et historiques présentes"
    )

    # =========================================================================
    # Historique
    # =========================================================================

    validate_previous_features(
        df,
        dataset_name
    )

    # =========================================================================
    # Duplicates
    # =========================================================================

    duplicate_count = int(
        df.duplicated().sum()
    )

    if duplicate_count > 0:

        print(
            f"⚠ {duplicate_count} lignes complètement "
            f"dupliquées détectées."
        )

    else:

        print(
            "✓ Aucune ligne complètement dupliquée"
        )

    print(
        f"\nShape finale : {df.shape}"
    )


# =============================================================================
# CLEAN INTERNAL COLUMNS
# =============================================================================

def clean_internal_columns(df):

    df = df.copy()

    if "_event_time_numeric" in df.columns:

        df = df.drop(
            columns=[
                "_event_time_numeric"
            ]
        )

    return df


# =============================================================================
# PROCESS DATASET
# =============================================================================

def process_dataset(
    input_path,
    output_path,
    dataset_name
):

    # =========================================================================
    # LOAD
    # =========================================================================

    df = load_dataset(
        input_path,
        dataset_name
    )

    original_shape = df.shape

    # =========================================================================
    # CHECK
    # =========================================================================

    check_required_columns(
        df,
        dataset_name
    )

    # =========================================================================
    # TIME
    # =========================================================================

    df = prepare_time_column(
        df,
        dataset_name
    )

    validate_time_unit(
        df,
        dataset_name
    )

    # =========================================================================
    # SORT
    # =========================================================================

    df = sort_chronologically(
        df,
        dataset_name
    )

    # =========================================================================
    # CREATE HISTORY
    # =========================================================================

    df = create_previous_event_features(
        df,
        dataset_name
    )

    # =========================================================================
    # REMOVE FUTURE FEATURES
    # =========================================================================

    df = remove_future_risk_features(
        df,
        dataset_name
    )

    # =========================================================================
    # REMOVE SEQUENCE METADATA
    # =========================================================================

    df = remove_classical_metadata(
        df,
        dataset_name
    )

    # =========================================================================
    # FINAL VALIDATION
    # =========================================================================

    validate_final_dataset(
        df,
        dataset_name
    )

    # =========================================================================
    # CLEAN INTERNAL
    # =========================================================================

    df = clean_internal_columns(
        df
    )

    # =========================================================================
    # SAVE
    # =========================================================================

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n✓ Dataset sauvegardé :\n{output_path}"
    )

    print(
        f"Shape originale : {original_shape}"
    )

    print(
        f"Shape finale    : {df.shape}"
    )

    return df


# =============================================================================
# MAIN
# =============================================================================

def main():

    print_header(
        "PREPARATION DATASETS CLASSIQUES"
    )

    print(
        """
OBJECTIF
--------
Préparer les datasets pour XGBoost / LightGBM.

RÈGLES
------
✓ Données augmentées déjà disponibles
✓ Aucune nouvelle augmentation
✓ Aucun SMOTE
✓ Aucun scaling
✓ Aucun entraînement
✓ Temps en secondes
✓ Chronologie par hadm_id
✓ clinical_event_time = référence temporelle
✓ event_order = tie-breaker uniquement
"""
    )

    # =========================================================================
    # TRAIN
    # =========================================================================

    train_df = process_dataset(
        TRAIN_PATH,
        TRAIN_OUTPUT,
        "TRAIN"
    )

    # =========================================================================
    # VALIDATION
    # =========================================================================

    validation_df = process_dataset(
        VALIDATION_PATH,
        VALIDATION_OUTPUT,
        "VALIDATION"
    )

    # =========================================================================
    # TEST
    # =========================================================================

    test_df = process_dataset(
        TEST_PATH,
        TEST_OUTPUT,
        "TEST"
    )

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print_header(
        "PREPARATION TERMINÉE"
    )

    print(
        f"""
TRAIN
-----
Shape : {train_df.shape}
HADM  : {train_df[GROUP_COLUMN].nunique()}

VALIDATION
----------
Shape : {validation_df.shape}
HADM  : {validation_df[GROUP_COLUMN].nunique()}

TEST
----
Shape : {test_df.shape}
HADM  : {test_df[GROUP_COLUMN].nunique()}

✓ Les trois datasets sont prêts.
✓ Aucune augmentation supplémentaire.
✓ Aucun SMOTE supplémentaire.
✓ Aucun scaling.
✓ Temps conservés en secondes.
✓ Historique construit par hospitalisation.
"""
    )


# =============================================================================
# RUN
# =============================================================================

if __name__ == "__main__":

    main()