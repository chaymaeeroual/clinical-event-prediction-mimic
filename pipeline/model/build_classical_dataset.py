from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

np.random.seed(SEED)


# ============================================================
# IDENTIFIANTS
# ============================================================

ID_COLUMNS = [
    "subject_id",
    "hadm_id",
]


# ============================================================
# COLONNES ÉVÉNEMENT
# ============================================================

EVENT_COLUMN = "clinical_event"

TIME_COLUMN = "clinical_event_time"

ORDER_COLUMN = "event_order"


# ============================================================
# FEATURES HISTORIQUES
# ============================================================

HISTORICAL_FEATURES = [
    "previous_clinical_event",
    "has_previous_event",
    "time_since_previous_event",
]


# ============================================================
# COLONNES À SUPPRIMER DE X
#
# Ces colonnes ne doivent PAS entrer dans X.
# ============================================================

FORBIDDEN_FEATURE_COLUMNS = {

    # --------------------------------------------------------
    # Identifiants
    # --------------------------------------------------------

    "subject_id",
    "hadm_id",

    # --------------------------------------------------------
    # Target événement
    # --------------------------------------------------------

    "next_clinical_event",

    # --------------------------------------------------------
    # Target temps
    # --------------------------------------------------------

    "time_to_next_event",

    # --------------------------------------------------------
    # Temps de l'événement actuel
    #
    # Utilisé uniquement pour construire la cible temporelle.
    # --------------------------------------------------------

    "clinical_event_time",

    # --------------------------------------------------------
    # Ordre
    # --------------------------------------------------------

    "event_order",

    # --------------------------------------------------------
    # Colonnes internes
    # --------------------------------------------------------

    "_event_time_numeric",
    "_next_event_time_numeric",

    # --------------------------------------------------------
    # Colonnes de séquence
    #
    # Elles proviennent du pipeline séquentiel.
    # Elles ne doivent pas être utilisées par XGBoost/LightGBM.
    # --------------------------------------------------------

    "sequence_id",
    "source",
    "timestep",
    "sequence_length",

    # --------------------------------------------------------
    # ANCIENNES cibles temporelles éventuelles
    # --------------------------------------------------------

    "time_to_next_event_class",
    "y_time_class",

    # --------------------------------------------------------
    # COLONNES TEMPORELLES PROBLÉMATIQUES
    #
    # On les supprime explicitement.
    #
    # Elles peuvent contenir des timestamps différents,
    # des NaN ou des représentations temporelles incompatibles.
    #
    # Elles ne sont pas nécessaires pour le modèle classique.
    # --------------------------------------------------------

    "prescription_starttime",
    "prescription_stoptime",
    "lab_time",
}


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"


# ============================================================
# INPUT
# ============================================================

TRAIN_PATH = (
    DATA_DIR
    / "model_ready"
    / "train_classical.csv"
)

VALIDATION_PATH = (
    DATA_DIR
    / "model_ready"
    / "validation_classical.csv"
)

TEST_PATH = (
    DATA_DIR
    / "model_ready"
    / "test_classical.csv"
)


# ============================================================
# OUTPUT
# ============================================================

MODEL_READY_DIR = (
    DATA_DIR
    / "model_ready"
)

XY_DIR = (
    MODEL_READY_DIR
    / "x_y"
)

XY_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# OUTPUT X / Y
# ============================================================

TRAIN_X_PATH = (
    XY_DIR
    / "X_train.npy"
)

TRAIN_Y_EVENT_PATH = (
    XY_DIR
    / "y_event_train.npy"
)

TRAIN_Y_TIME_PATH = (
    XY_DIR
    / "y_time_seconds_train.npy"
)

TRAIN_METADATA_PATH = (
    XY_DIR
    / "train_metadata.csv"
)

TRAIN_FEATURE_NAMES_PATH = (
    XY_DIR
    / "feature_names_train.txt"
)


VALIDATION_X_PATH = (
    XY_DIR
    / "X_validation.npy"
)

VALIDATION_Y_EVENT_PATH = (
    XY_DIR
    / "y_event_validation.npy"
)

VALIDATION_Y_TIME_PATH = (
    XY_DIR
    / "y_time_seconds_validation.npy"
)

VALIDATION_METADATA_PATH = (
    XY_DIR
    / "validation_metadata.csv"
)

VALIDATION_FEATURE_NAMES_PATH = (
    XY_DIR
    / "feature_names_validation.txt"
)


TEST_X_PATH = (
    XY_DIR
    / "X_test.npy"
)

TEST_Y_EVENT_PATH = (
    XY_DIR
    / "y_event_test.npy"
)

TEST_Y_TIME_PATH = (
    XY_DIR
    / "y_time_seconds_test.npy"
)

TEST_METADATA_PATH = (
    XY_DIR
    / "test_metadata.csv"
)

TEST_FEATURE_NAMES_PATH = (
    XY_DIR
    / "feature_names_test.txt"
)


# ============================================================
# PRINT HEADER
# ============================================================

def print_header(title):

    print("\n")
    print("#" * 80)
    print(title)
    print("#" * 80)


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(
    path,
    dataset_name
):

    print_header(
        f"LOAD {dataset_name}"
    )

    if not path.exists():

        raise FileNotFoundError(
            f"\n"
            f"Fichier introuvable :\n"
            f"{path}"
        )

    df = pd.read_csv(path)

    print(
        f"✓ {dataset_name} chargé"
    )

    print(
        f"Path  : {path}"
    )

    print(
        f"Shape : {df.shape}"
    )

    return df


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

def check_required_columns(
    df,
    dataset_name
):

    print_header(
        f"CHECK REQUIRED COLUMNS - {dataset_name}"
    )

    required_columns = [

        "subject_id",

        "hadm_id",

        "clinical_event",

        "clinical_event_time",

        "event_order",

        "previous_clinical_event",

        "has_previous_event",

        "time_since_previous_event",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "\n"
            f"Dataset : {dataset_name}\n\n"
            "Colonnes manquantes :\n"
            f"{missing_columns}\n\n"
            "Colonnes disponibles :\n"
            f"{list(df.columns)}"
        )

    print(
        "✓ Toutes les colonnes nécessaires "
        "sont présentes."
    )


# ============================================================
# REMOVE SEQUENCE / PROBLEMATIC TIME COLUMNS
# ============================================================

def remove_unwanted_columns(
    df,
    dataset_name
):

    print_header(
        f"REMOVE UNWANTED COLUMNS - {dataset_name}"
    )

    df = df.copy()

    columns_to_remove = [

        # ----------------------------------------------------
        # Colonnes séquentielles
        # ----------------------------------------------------

        "sequence_id",
        "source",
        "timestep",
        "sequence_length",

        # ----------------------------------------------------
        # Colonnes temporelles qui posent problème
        # ----------------------------------------------------

        "prescription_starttime",
        "prescription_stoptime",
        "lab_time",
    ]

    existing_columns = [
        column
        for column in columns_to_remove
        if column in df.columns
    ]

    if existing_columns:

        print(
            "\nColonnes supprimées :"
        )

        for column in existing_columns:

            print(
                f"  ✓ {column}"
            )

        df = df.drop(
            columns=existing_columns
        )

    else:

        print(
            "Aucune colonne à supprimer."
        )

    print(
        f"\nShape après suppression : "
        f"{df.shape}"
    )

    return df


# ============================================================
# PREPARE EVENT TIME
# ============================================================

def prepare_event_time(
    df,
    dataset_name
):

    print_header(
        f"PREPARE EVENT TIME - {dataset_name}"
    )

    df = df.copy()

    # --------------------------------------------------------
    # Conversion numérique
    # --------------------------------------------------------

    numeric_time = pd.to_numeric(
        df[TIME_COLUMN],
        errors="coerce"
    )

    valid_ratio = (
        numeric_time.notna().mean()
    )

    # --------------------------------------------------------
    # Cas timestamp numérique
    # --------------------------------------------------------

    if valid_ratio >= 0.95:

        df["_event_time_numeric"] = (
            numeric_time.astype(
                np.float64
            )
        )

        print(
            "✓ clinical_event_time interprété "
            "comme Unix timestamp en secondes."
        )

    # --------------------------------------------------------
    # Cas datetime
    # --------------------------------------------------------

    else:

        datetime_time = pd.to_datetime(
            df[TIME_COLUMN],
            errors="coerce"
        )

        if datetime_time.isna().all():

            raise ValueError(
                "\n"
                f"Impossible de convertir "
                f"{TIME_COLUMN}."
            )

        df["_event_time_numeric"] = (
            datetime_time.astype(
                "int64"
            )
            / 1_000_000_000
        )

        print(
            "✓ clinical_event_time converti "
            "depuis datetime vers secondes Unix."
        )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    invalid_count = int(
        df[
            "_event_time_numeric"
        ]
        .isna()
        .sum()
    )

    if invalid_count > 0:

        raise ValueError(
            "\n"
            f"{invalid_count} valeurs invalides "
            f"dans {TIME_COLUMN}."
        )

    # --------------------------------------------------------
    # Finite
    # --------------------------------------------------------

    if not np.isfinite(
        df[
            "_event_time_numeric"
        ].to_numpy(
            dtype=np.float64
        )
    ).all():

        raise ValueError(
            f"\n"
            f"{TIME_COLUMN} contient "
            "NaN ou Inf."
        )

    # --------------------------------------------------------
    # Informations
    # --------------------------------------------------------

    print(
        f"Valeur minimale : "
        f"{df['_event_time_numeric'].min()}"
    )

    print(
        f"Valeur maximale : "
        f"{df['_event_time_numeric'].max()}"
    )

    print(
        f"Valeur médiane : "
        f"{df['_event_time_numeric'].median()}"
    )

    # --------------------------------------------------------
    # Vérification datetime
    # --------------------------------------------------------

    datetime_values = pd.to_datetime(
        df[
            "_event_time_numeric"
        ],
        unit="s",
        errors="coerce"
    )

    if datetime_values.isna().any():

        raise ValueError(
            "\n"
            "Impossible de convertir "
            "clinical_event_time en datetime."
        )

    print(
        f"Période : "
        f"{datetime_values.min()} "
        f"→ "
        f"{datetime_values.max()}"
    )

    return df


# ============================================================
# SORT CHRONOLOGICALLY
# ============================================================

def sort_chronologically(
    df,
    dataset_name
):

    print_header(
        f"SORT CHRONOLOGICALLY - {dataset_name}"
    )

    df = df.copy()

    # --------------------------------------------------------
    # IMPORTANT
    #
    # Chronologie PAR HADm_ID.
    #
    # subject_id n'est PAS utilisé comme unité temporelle.
    # --------------------------------------------------------

    df = df.sort_values(
        by=[
            "hadm_id",
            "_event_time_numeric",
            ORDER_COLUMN,
        ],
        kind="mergesort"
    ).reset_index(
        drop=True
    )

    print(
        "✓ Données triées."
    )

    print(
        "Ordre :"
    )

    print(
        "  1. hadm_id"
    )

    print(
        "  2. clinical_event_time"
    )

    print(
        "  3. event_order"
    )

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    negative_differences = 0

    for _, group in df.groupby(
        "hadm_id",
        sort=False
    ):

        times = (
            group[
                "_event_time_numeric"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        if len(times) <= 1:
            continue

        differences = np.diff(
            times
        )

        negative_differences += int(
            (
                differences < 0
            ).sum()
        )

    if negative_differences > 0:

        raise ValueError(
            "\n"
            f"{negative_differences} "
            "différences temporelles négatives."
        )

    print(
        "✓ Chronologie vérifiée "
        "à l'intérieur de chaque hadm_id."
    )

    return df


# ============================================================
# BUILD NEXT EVENT TARGETS
# ============================================================

def build_next_event_targets(
    df,
    dataset_name
):

    print_header(
        f"BUILD NEXT EVENT TARGETS - {dataset_name}"
    )

    df = df.copy()

    # ========================================================
    # NEXT EVENT
    # ========================================================

    df[
        "next_clinical_event"
    ] = (
        df
        .groupby(
            "hadm_id",
            sort=False
        )[EVENT_COLUMN]
        .shift(-1)
    )

    # ========================================================
    # NEXT EVENT TIME
    # ========================================================

    df[
        "_next_event_time_numeric"
    ] = (
        df
        .groupby(
            "hadm_id",
            sort=False
        )["_event_time_numeric"]
        .shift(-1)
    )

    # ========================================================
    # TIME TO NEXT EVENT
    # ========================================================

    df[
        "time_to_next_event"
    ] = (
        df[
            "_next_event_time_numeric"
        ]
        -
        df[
            "_event_time_numeric"
        ]
    )

    # ========================================================
    # DERNIER ÉVÉNEMENT
    # ========================================================

    last_event_mask = (
        df[
            "next_clinical_event"
        ]
        .isna()
    )

    last_event_count = int(
        last_event_mask.sum()
    )

    print(
        f"Nombre de derniers événements "
        f"de séjour : {last_event_count}"
    )

    # ========================================================
    # REMOVE LAST EVENTS
    # ========================================================

    df = df[
        ~last_event_mask
    ].copy()

    # ========================================================
    # VALIDATE TARGET
    # ========================================================

    if df[
        "next_clinical_event"
    ].isna().any():

        raise ValueError(
            "next_clinical_event contient encore "
            "des NaN."
        )

    if df[
        "time_to_next_event"
    ].isna().any():

        raise ValueError(
            "time_to_next_event contient encore "
            "des NaN."
        )

    # ========================================================
    # NEGATIVE TIME
    # ========================================================

    negative_time = (
        df[
            "time_to_next_event"
        ] < 0
    )

    negative_count = int(
        negative_time.sum()
    )

    if negative_count > 0:

        raise ValueError(
            "\n"
            f"{negative_count} valeurs négatives "
            "dans time_to_next_event."
        )

    # ========================================================
    # FINITE
    # ========================================================

    if not np.isfinite(
        df[
            "time_to_next_event"
        ].to_numpy(
            dtype=np.float64
        )
    ).all():

        raise ValueError(
            "time_to_next_event contient "
            "NaN ou Inf."
        )

    # ========================================================
    # TYPES
    # ========================================================

    df[
        "next_clinical_event"
    ] = pd.to_numeric(
        df[
            "next_clinical_event"
        ],
        errors="raise"
    ).astype(
        np.int64
    )

    df[
        "time_to_next_event"
    ] = (
        df[
            "time_to_next_event"
        ]
        .astype(
            np.float64
        )
    )

    # ========================================================
    # STATISTICS
    # ========================================================

    print(
        "\nStatistiques "
        "time_to_next_event :"
    )

    print(
        df[
            "time_to_next_event"
        ].describe()
    )

    # ========================================================
    # DISTRIBUTION
    # ========================================================

    print(
        "\nDistribution "
        "next_clinical_event :"
    )

    print(
        df[
            "next_clinical_event"
        ]
        .value_counts()
        .sort_index()
        .to_string()
    )

    return df


# ============================================================
# DEFINE FEATURES
# ============================================================

def define_features(
    df,
    dataset_name
):

    print_header(
        f"DEFINE FEATURES - {dataset_name}"
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    feature_columns = [
        column
        for column in df.columns
        if column
        not in FORBIDDEN_FEATURE_COLUMNS
    ]

    # --------------------------------------------------------
    # Vérifier clinical_event
    # --------------------------------------------------------

    if EVENT_COLUMN not in feature_columns:

        raise ValueError(
            "\n"
            "ERREUR : clinical_event actuel "
            "n'est pas présent dans X."
        )

    # --------------------------------------------------------
    # Vérifier historique
    # --------------------------------------------------------

    for column in HISTORICAL_FEATURES:

        if column not in feature_columns:

            raise ValueError(
                "\n"
                f"Feature historique manquante : "
                f"{column}"
            )

    # --------------------------------------------------------
    # Vérifier colonnes temporelles interdites
    # --------------------------------------------------------

    problematic_time_columns = [
        "prescription_starttime",
        "prescription_stoptime",
        "lab_time",
    ]

    still_present = [
        column
        for column in problematic_time_columns
        if column in feature_columns
    ]

    if still_present:

        raise ValueError(
            "\n"
            "ERREUR : des colonnes temporelles "
            "problématiques sont encore dans X :\n"
            f"{still_present}"
        )

    # --------------------------------------------------------
    # Vérifier colonnes séquence
    # --------------------------------------------------------

    sequence_columns = [
        "sequence_id",
        "source",
        "timestep",
        "sequence_length",
    ]

    sequence_still_present = [
        column
        for column in sequence_columns
        if column in feature_columns
    ]

    if sequence_still_present:

        raise ValueError(
            "\n"
            "ERREUR : colonnes de séquence "
            "encore présentes dans X :\n"
            f"{sequence_still_present}"
        )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    nan_counts = (
        df[
            feature_columns
        ]
        .isna()
        .sum()
    )

    nan_columns = (
        nan_counts[
            nan_counts > 0
        ]
    )

    if len(nan_columns) > 0:

        raise ValueError(
            "\n"
            "NaN détectés dans X :\n"
            f"{nan_columns}"
        )

    # --------------------------------------------------------
    # Numeric
    # --------------------------------------------------------

    non_numeric_columns = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(
            df[column]
        )
    ]

    if non_numeric_columns:

        raise ValueError(
            "\n"
            "X contient des colonnes non numériques :\n"
            f"{non_numeric_columns}\n\n"
            "Le preprocessing/encoding doit être "
            "effectué avant ce builder."
        )

    # --------------------------------------------------------
    # Affichage
    # --------------------------------------------------------

    print(
        f"\nNombre de features : "
        f"{len(feature_columns)}"
    )

    print(
        "\nFEATURES UTILISÉES DANS X :"
    )

    for index, column in enumerate(
        feature_columns
    ):

        print(
            f"{index:03d} : {column}"
        )

    print(
        "\n✓ clinical_event actuel "
        "présent dans X."
    )

    print(
        "\n✓ Features historiques présentes :"
    )

    for column in HISTORICAL_FEATURES:

        print(
            f"  ✓ {column}"
        )

    return feature_columns


# ============================================================
# BUILD X / Y
# ============================================================

def build_xy(
    df,
    feature_columns,
    dataset_name
):

    print_header(
        f"BUILD X / Y - {dataset_name}"
    )

    # ========================================================
    # X
    # ========================================================

    X = (
        df[
            feature_columns
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    # ========================================================
    # Y EVENT
    # ========================================================

    y_event = (
        df[
            "next_clinical_event"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    # ========================================================
    # Y TIME
    #
    # Régression continue en secondes.
    # ========================================================

    y_time_seconds = (
        df[
            "time_to_next_event"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    # ========================================================
    # SHAPES
    # ========================================================

    if len(X) != len(y_event):

        raise ValueError(
            "X et y_event ont "
            "des tailles différentes."
        )

    if len(X) != len(y_time_seconds):

        raise ValueError(
            "X et y_time_seconds "
            "ont des tailles différentes."
        )

    # ========================================================
    # FINITE X
    # ========================================================

    if not np.isfinite(X).all():

        raise ValueError(
            "X contient NaN ou Inf."
        )

    # ========================================================
    # FINITE Y TIME
    # ========================================================

    if not np.isfinite(
        y_time_seconds
    ).all():

        raise ValueError(
            "y_time_seconds contient "
            "NaN ou Inf."
        )

    # ========================================================
    # TIME >= 0
    # ========================================================

    if (
        y_time_seconds < 0
    ).any():

        raise ValueError(
            "y_time_seconds contient "
            "des valeurs négatives."
        )

    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"\nX shape : {X.shape}"
    )

    print(
        f"y_event shape : "
        f"{y_event.shape}"
    )

    print(
        f"y_time_seconds shape : "
        f"{y_time_seconds.shape}"
    )

    # ========================================================
    # EVENT DISTRIBUTION
    # ========================================================

    print(
        "\nDistribution y_event :"
    )

    unique_events, counts = np.unique(
        y_event,
        return_counts=True
    )

    for event, count in zip(
        unique_events,
        counts
    ):

        print(
            f"Event {event} : {count}"
        )

    # ========================================================
    # TIME STATISTICS
    # ========================================================

    print(
        "\nStatistiques y_time_seconds :"
    )

    print(
        f"Min    : "
        f"{y_time_seconds.min():.2f} sec"
    )

    print(
        f"Max    : "
        f"{y_time_seconds.max():.2f} sec"
    )

    print(
        f"Mean   : "
        f"{y_time_seconds.mean():.2f} sec"
    )

    print(
        f"Median : "
        f"{np.median(y_time_seconds):.2f} sec"
    )

    return (
        X,
        y_event,
        y_time_seconds
    )


# ============================================================
# BUILD METADATA
# ============================================================

def build_metadata(
    df
):

    metadata_columns = [

        "subject_id",

        "hadm_id",

        "event_order",

        "clinical_event",

        "clinical_event_time",

        "previous_clinical_event",

        "has_previous_event",

        "time_since_previous_event",

        "next_clinical_event",

        "time_to_next_event",
    ]

    available_columns = [
        column
        for column in metadata_columns
        if column in df.columns
    ]

    metadata = (
        df[
            available_columns
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    return metadata


# ============================================================
# SAVE DATASET
# ============================================================

def save_dataset(
    X,
    y_event,
    y_time_seconds,
    metadata,
    feature_columns,
    dataset_name
):

    dataset_name_lower = (
        dataset_name.lower()
    )

    # ========================================================
    # PATHS
    # ========================================================

    if dataset_name_lower == "train":

        X_path = TRAIN_X_PATH

        y_event_path = (
            TRAIN_Y_EVENT_PATH
        )

        y_time_path = (
            TRAIN_Y_TIME_PATH
        )

        metadata_path = (
            TRAIN_METADATA_PATH
        )

        feature_names_path = (
            TRAIN_FEATURE_NAMES_PATH
        )

    elif dataset_name_lower == "validation":

        X_path = VALIDATION_X_PATH

        y_event_path = (
            VALIDATION_Y_EVENT_PATH
        )

        y_time_path = (
            VALIDATION_Y_TIME_PATH
        )

        metadata_path = (
            VALIDATION_METADATA_PATH
        )

        feature_names_path = (
            VALIDATION_FEATURE_NAMES_PATH
        )

    elif dataset_name_lower == "test":

        X_path = TEST_X_PATH

        y_event_path = (
            TEST_Y_EVENT_PATH
        )

        y_time_path = (
            TEST_Y_TIME_PATH
        )

        metadata_path = (
            TEST_METADATA_PATH
        )

        feature_names_path = (
            TEST_FEATURE_NAMES_PATH
        )

    else:

        raise ValueError(
            f"Dataset inconnu : "
            f"{dataset_name}"
        )

    # ========================================================
    # SAVE X
    # ========================================================

    np.save(
        X_path,
        X
    )

    # ========================================================
    # SAVE Y EVENT
    # ========================================================

    np.save(
        y_event_path,
        y_event
    )

    # ========================================================
    # SAVE Y TIME
    # ========================================================

    np.save(
        y_time_path,
        y_time_seconds
    )

    # ========================================================
    # SAVE METADATA
    # ========================================================

    metadata.to_csv(
        metadata_path,
        index=False
    )

    # ========================================================
    # SAVE FEATURE NAMES
    # ========================================================

    with open(
        feature_names_path,
        "w",
        encoding="utf-8"
    ) as file:

        for feature in feature_columns:

            file.write(
                feature + "\n"
            )

    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"\n✓ X : {X_path}"
    )

    print(
        f"✓ y_event : {y_event_path}"
    )

    print(
        f"✓ y_time_seconds : {y_time_path}"
    )

    print(
        f"✓ metadata : {metadata_path}"
    )

    print(
        f"✓ feature names : "
        f"{feature_names_path}"
    )


# ============================================================
# VALIDATE FINAL DATASET
# ============================================================

def validate_final_dataset(
    X,
    y_event,
    y_time_seconds,
    feature_columns,
    dataset_name
):

    print_header(
        f"FINAL VALIDATION - {dataset_name}"
    )

    # --------------------------------------------------------
    # Shapes
    # --------------------------------------------------------

    print(
        f"X                : {X.shape}"
    )

    print(
        f"y_event          : {y_event.shape}"
    )

    print(
        f"y_time_seconds   : "
        f"{y_time_seconds.shape}"
    )

    print(
        f"Features          : "
        f"{len(feature_columns)}"
    )

    # --------------------------------------------------------
    # Dimensions
    # --------------------------------------------------------

    if X.ndim != 2:

        raise ValueError(
            "X doit être 2D."
        )

    if y_event.ndim != 1:

        raise ValueError(
            "y_event doit être 1D."
        )

    if y_time_seconds.ndim != 1:

        raise ValueError(
            "y_time_seconds doit être 1D."
        )

    # --------------------------------------------------------
    # Consistency
    # --------------------------------------------------------

    if (
        X.shape[0]
        !=
        y_event.shape[0]
    ):

        raise ValueError(
            "X et y_event incompatibles."
        )

    if (
        X.shape[0]
        !=
        y_time_seconds.shape[0]
    ):

        raise ValueError(
            "X et y_time_seconds incompatibles."
        )

    # --------------------------------------------------------
    # Finite
    # --------------------------------------------------------

    if not np.isfinite(X).all():

        raise ValueError(
            "X contient NaN ou Inf."
        )

    if not np.isfinite(
        y_time_seconds
    ).all():

        raise ValueError(
            "y_time_seconds contient "
            "NaN ou Inf."
        )

    # --------------------------------------------------------
    # Time >= 0
    # --------------------------------------------------------

    if (
        y_time_seconds < 0
    ).any():

        raise ValueError(
            "y_time_seconds contient "
            "des valeurs négatives."
        )

    # --------------------------------------------------------
    # Feature count
    # --------------------------------------------------------

    if (
        X.shape[1]
        !=
        len(feature_columns)
    ):

        raise ValueError(
            "Nombre de colonnes X "
            "incohérent avec feature_columns."
        )

    print(
        "\n✓ X valide"
    )

    print(
        "✓ y_event valide"
    )

    print(
        "✓ y_time_seconds valide"
    )

    print(
        "✓ Dimensions cohérentes"
    )

    print(
        "✓ Régression temporelle prête"
    )


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    input_path,
    dataset_name
):

    # ========================================================
    # LOAD
    # ========================================================

    df = load_dataset(
        input_path,
        dataset_name
    )

    # ========================================================
    # CHECK
    # ========================================================

    check_required_columns(
        df,
        dataset_name
    )

    # ========================================================
    # REMOVE UNWANTED COLUMNS
    #
    # IMPORTANT :
    #
    # Cette étape supprime :
    #
    # sequence_id
    # source
    # timestep
    # sequence_length
    #
    # et :
    #
    # prescription_starttime
    # prescription_stoptime
    # lab_time
    # ========================================================

    df = remove_unwanted_columns(
        df,
        dataset_name
    )

    # ========================================================
    # PREPARE EVENT TIME
    #
    # clinical_event_time est conservé ici uniquement
    # pour calculer la chronologie et la cible temporelle.
    # ========================================================

    df = prepare_event_time(
        df,
        dataset_name
    )

    # ========================================================
    # SORT
    # ========================================================

    df = sort_chronologically(
        df,
        dataset_name
    )

    # ========================================================
    # BUILD NEXT EVENT TARGET
    # ========================================================

    df = build_next_event_targets(
        df,
        dataset_name
    )

    # ========================================================
    # DEFINE FEATURES
    # ========================================================

    feature_columns = define_features(
        df,
        dataset_name
    )

    # ========================================================
    # BUILD X / Y
    # ========================================================

    (
        X,
        y_event,
        y_time_seconds
    ) = build_xy(
        df,
        feature_columns,
        dataset_name
    )

    # ========================================================
    # METADATA
    # ========================================================

    metadata = build_metadata(
        df
    )

    # ========================================================
    # SAVE
    # ========================================================

    save_dataset(
        X,
        y_event,
        y_time_seconds,
        metadata,
        feature_columns,
        dataset_name
    )

    # ========================================================
    # VALIDATE
    # ========================================================

    validate_final_dataset(
        X,
        y_event,
        y_time_seconds,
        feature_columns,
        dataset_name
    )

    return {
        "X": X,
        "y_event": y_event,
        "y_time_seconds": y_time_seconds,
        "metadata": metadata,
        "feature_columns": feature_columns,
    }


# ============================================================
# CHECK FEATURE CONSISTENCY
# ============================================================

def check_feature_consistency(
    train_result,
    validation_result,
    test_result
):

    print_header(
        "CHECK TRAIN / VALIDATION / TEST FEATURES"
    )

    train_features = (
        train_result[
            "feature_columns"
        ]
    )

    validation_features = (
        validation_result[
            "feature_columns"
        ]
    )

    test_features = (
        test_result[
            "feature_columns"
        ]
    )

    # ========================================================
    # TRAIN VS VALIDATION
    # ========================================================

    if train_features != validation_features:

        print(
            "\nTRAIN FEATURES :"
        )

        print(
            train_features
        )

        print(
            "\nVALIDATION FEATURES :"
        )

        print(
            validation_features
        )

        raise ValueError(
            "\n"
            "TRAIN et VALIDATION n'ont pas "
            "exactement les mêmes features."
        )

    # ========================================================
    # TRAIN VS TEST
    # ========================================================

    if train_features != test_features:

        print(
            "\nTRAIN FEATURES :"
        )

        print(
            train_features
        )

        print(
            "\nTEST FEATURES :"
        )

        print(
            test_features
        )

        raise ValueError(
            "\n"
            "TRAIN et TEST n'ont pas "
            "exactement les mêmes features."
        )

    print(
        "✓ TRAIN / VALIDATION / TEST "
        "ont exactement les mêmes features."
    )

    # ========================================================
    # HISTORICAL FEATURES
    # ========================================================

    print(
        "\nFeatures historiques :"
    )

    for column in HISTORICAL_FEATURES:

        if column in train_features:

            print(
                f"✓ {column}"
            )

        else:

            raise ValueError(
                f"{column} absent de X."
            )

    # ========================================================
    # CURRENT EVENT
    # ========================================================

    if EVENT_COLUMN in train_features:

        print(
            "\n✓ clinical_event actuel "
            "présent dans X."
        )

    else:

        raise ValueError(
            "clinical_event absent de X."
        )

    # ========================================================
    # CHECK FORBIDDEN COLUMNS
    # ========================================================

    forbidden_columns = [
        "subject_id",
        "hadm_id",
        "clinical_event_time",
        "event_order",
        "next_clinical_event",
        "time_to_next_event",

        "sequence_id",
        "source",
        "timestep",
        "sequence_length",

        "prescription_starttime",
        "prescription_stoptime",
        "lab_time",

        "time_to_next_event_class",
        "y_time_class",
    ]

    print(
        "\nVérification des colonnes interdites :"
    )

    for column in forbidden_columns:

        if column not in train_features:

            print(
                f"✓ {column} absent de X"
            )

        else:

            raise ValueError(
                "\n"
                f"Fuite potentielle : "
                f"{column} est présent dans X."
            )

    print(
        "\n✓ Aucune colonne interdite "
        "dans X."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print_header(
        "BUILD CLINICAL DATASET FOR CLASSICAL MODELS"
    )

    print(
        "\nObjectif :"
    )

    print(
        "Construire les datasets X / Y "
        "pour XGBoost / LightGBM."
    )

    print(
        "\nSCÉNARIO :"
    )

    print(
        "Événement actuel"
    )

    print(
        "       ↓"
    )

    print(
        "       X"
    )

    print(
        "       ↓"
    )

    print(
        "┌────────────────────────────────────┐"
    )

    print(
        "│ Classification : prochain événement│"
    )

    print(
        "│ Régression : temps jusqu'au suivant│"
    )

    print(
        "└────────────────────────────────────┘"
    )

    print(
        "\nFEATURES HISTORIQUES :"
    )

    print(
        "  ✓ previous_clinical_event"
    )

    print(
        "  ✓ has_previous_event"
    )

    print(
        "  ✓ time_since_previous_event"
    )

    print(
        "\nÉVÉNEMENT ACTUEL :"
    )

    print(
        "  ✓ clinical_event"
    )

    print(
        "\nTARGETS :"
    )

    print(
        "  ✓ y_event = next_clinical_event"
    )

    print(
        "  ✓ y_time_seconds = time_to_next_event"
    )

    print(
        "\nCOLONNES SUPPRIMÉES :"
    )

    print(
        "  ✓ sequence_id"
    )

    print(
        "  ✓ source"
    )

    print(
        "  ✓ timestep"
    )

    print(
        "  ✓ sequence_length"
    )

    print(
        "  ✓ prescription_starttime"
    )

    print(
        "  ✓ prescription_stoptime"
    )

    print(
        "  ✓ lab_time"
    )

    print(
        "\nCOLONNES NON UTILISÉES COMME FEATURES :"
    )

    print(
        "  ✓ subject_id"
    )

    print(
        "  ✓ hadm_id"
    )

    print(
        "  ✓ clinical_event_time"
    )

    print(
        "  ✓ event_order"
    )

    print(
        "\nIMPORTANT :"
    )

    print(
        "  ✓ Pas de séquences"
    )

    print(
        "  ✓ Pas de scaling"
    )

    print(
        "  ✓ Pas de SMOTE"
    )

    print(
        "  ✓ Pas de scaler"
    )

    print(
        "  ✓ Pas d'entraînement"
    )

    print(
        "  ✓ y_time = régression continue "
        "en secondes"
    )

    print(
        f"\nOutput directory :\n{XY_DIR}"
    )

    # ========================================================
    # TRAIN
    # ========================================================

    train_result = process_dataset(
        TRAIN_PATH,
        "TRAIN"
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    validation_result = process_dataset(
        VALIDATION_PATH,
        "VALIDATION"
    )

    # ========================================================
    # TEST
    # ========================================================

    test_result = process_dataset(
        TEST_PATH,
        "TEST"
    )

    # ========================================================
    # FEATURE CONSISTENCY
    # ========================================================

    check_feature_consistency(
        train_result,
        validation_result,
        test_result
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n")
    print("#" * 80)
    print("BUILD CLINICAL DATASET TERMINÉ")
    print("#" * 80)

    print(
        "\nTRAIN"
    )

    print(
        f"X              : "
        f"{train_result['X'].shape}"
    )

    print(
        f"y_event        : "
        f"{train_result['y_event'].shape}"
    )

    print(
        f"y_time_seconds : "
        f"{train_result['y_time_seconds'].shape}"
    )

    print(
        "\nVALIDATION"
    )

    print(
        f"X              : "
        f"{validation_result['X'].shape}"
    )

    print(
        f"y_event        : "
        f"{validation_result['y_event'].shape}"
    )

    print(
        f"y_time_seconds : "
        f"{validation_result['y_time_seconds'].shape}"
    )

    print(
        "\nTEST"
    )

    print(
        f"X              : "
        f"{test_result['X'].shape}"
    )

    print(
        f"y_event        : "
        f"{test_result['y_event'].shape}"
    )

    print(
        f"y_time_seconds : "
        f"{test_result['y_time_seconds'].shape}"
    )

    print(
        "\nNombre de features : "
        f"{len(train_result['feature_columns'])}"
    )

    print(
        "\nFichiers créés :"
    )

    print(
        f"  ✓ {TRAIN_X_PATH}"
    )

    print(
        f"  ✓ {TRAIN_Y_EVENT_PATH}"
    )

    print(
        f"  ✓ {TRAIN_Y_TIME_PATH}"
    )

    print(
        f"  ✓ {VALIDATION_X_PATH}"
    )

    print(
        f"  ✓ {VALIDATION_Y_EVENT_PATH}"
    )

    print(
        f"  ✓ {VALIDATION_Y_TIME_PATH}"
    )

    print(
        f"  ✓ {TEST_X_PATH}"
    )

    print(
        f"  ✓ {TEST_Y_EVENT_PATH}"
    )

    print(
        f"  ✓ {TEST_Y_TIME_PATH}"
    )

    print(
        "\n✓ Les données X/Y sont prêtes "
        "pour la phase de prédiction."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()