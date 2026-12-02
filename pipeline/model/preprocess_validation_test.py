# ============================================================
# preprocess_validation_test.py
#
# PREPROCESSING VALIDATION + TEST
#
# PIPELINE :
#
# TRAIN
#   encoder.pkl -> appris uniquement sur TRAIN
#   scaler.pkl  -> appris uniquement sur TRAIN
#
# VALIDATION / TEST
#   encoder -> transform logique
#   time conversion
#   scaler -> transform UNIQUEMENT
#
# IMPORTANT :
#   - aucun fit sur validation
#   - aucun fit sur test
#   - clinical_event reste 0..5 et NON scalé
#   - clinical_event_time devient secondes relatives
#     et reste NON scalé
#   - les 66 autres features sont scalées
#   - le scaler reçoit les 68 colonnes exactes
#
# SORTIE :
#   70 colonnes
#   2 IDs
#   68 features
#
# PAS DE SEQUENCE BUILDER ICI
# ============================================================

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ============================================================
# INPUT
# ============================================================

VALIDATION_INPUT = (
    DATA_DIR
    / "split"
    / "validation.csv"
)

TEST_INPUT = (
    DATA_DIR
    / "split"
    / "test.csv"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    DATA_DIR
    / "processed_validation_test"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VALIDATION_OUTPUT = (
    OUTPUT_DIR
    / "validation_preprocessed.csv"
)

TEST_OUTPUT = (
    OUTPUT_DIR
    / "test_preprocessed.csv"
)


# ============================================================
# ARTIFACTS
# ============================================================

ENCODER_PATH = (
    ARTIFACT_DIR
    / "encoder.pkl"
)

SCALER_PATH = (
    ARTIFACT_DIR
    / "scaler.pkl"
)


# ============================================================
# IDS
# ============================================================

ID_COLUMNS = [
    "subject_id",
    "hadm_id"
]


# ============================================================
# TIME COLUMNS
# ============================================================

TIME_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "first_administration_time",
    "last_administration_time",
    "lab_time",
    "clinical_event_time",
    "hcpcs_time"
]


# ============================================================
# CATEGORICAL COLUMNS
# ============================================================

CATEGORICAL_COLUMNS = [
    "first_careunit",
    "last_careunit",
    "first_service",
    "last_service",
    "primary_hcpcs",
    "clinical_event"
]


# ============================================================
# TARGETS
# ============================================================

EVENT_TARGET = "clinical_event"

TIME_TARGET = "clinical_event_time"


# ============================================================
# FEATURES
# ============================================================

EXPECTED_TOTAL_COLUMNS = 70
EXPECTED_FEATURE_COLUMNS = 68
EXPECTED_ID_COLUMNS = 2


# ============================================================
# NON-SCALED FEATURES
# ============================================================

NON_SCALED_COLUMNS = [
    "clinical_event",
    "clinical_event_time"
]


# ============================================================
# EXPECTED EVENTS
# ============================================================

EXPECTED_EVENT_MIN = 0
EXPECTED_EVENT_MAX = 5


# ============================================================
# LOAD ARTIFACTS
# ============================================================

def load_artifacts():

    print("=" * 70)
    print("LOADING TRAIN ARTIFACTS")
    print("=" * 70)

    # ========================================================
    # ENCODER
    # ========================================================

    if not ENCODER_PATH.exists():

        raise FileNotFoundError(
            f"Encoder introuvable :\n{ENCODER_PATH}"
        )

    encoder_data = joblib.load(
        ENCODER_PATH
    )

    print("\nEncoder :")
    print(f"  Path : {ENCODER_PATH}")
    print(f"  Type : {type(encoder_data)}")

    if not isinstance(
        encoder_data,
        dict
    ):

        raise TypeError(
            "encoder.pkl doit être un dictionnaire."
        )

    required_encoder_keys = [
        "category_mapping",
        "categorical_columns"
    ]

    for key in required_encoder_keys:

        if key not in encoder_data:

            raise ValueError(
                f"Clé absente dans encoder.pkl : {key}"
            )

    category_mapping = encoder_data[
        "category_mapping"
    ]

    encoder_categorical_columns = list(
        encoder_data[
            "categorical_columns"
        ]
    )

    print(
        "\nColonnes catégorielles de l'encoder :"
    )

    for column in encoder_categorical_columns:

        print(
            f"  - {column}"
        )

    # ========================================================
    # CHECK CATEGORICAL COLUMNS
    # ========================================================

    if encoder_categorical_columns != CATEGORICAL_COLUMNS:

        print(
            "\n⚠ Attention : ordre des colonnes "
            "catégorielles différent."
        )

        print(
            f"Config : {CATEGORICAL_COLUMNS}"
        )

        print(
            f"Encoder : {encoder_categorical_columns}"
        )

    # ========================================================
    # SCALER
    # ========================================================

    if not SCALER_PATH.exists():

        raise FileNotFoundError(
            f"Scaler introuvable :\n{SCALER_PATH}"
        )

    scaler_data = joblib.load(
        SCALER_PATH
    )

    print("\nScaler :")
    print(f"  Path : {SCALER_PATH}")
    print(f"  Type : {type(scaler_data)}")

    if not isinstance(
        scaler_data,
        dict
    ):

        raise TypeError(
            "scaler.pkl doit être un dictionnaire."
        )

    required_scaler_keys = [
        "scaler",
        "fitted_columns",
        "time_references"
    ]

    for key in required_scaler_keys:

        if key not in scaler_data:

            raise ValueError(
                f"Clé absente dans scaler.pkl : {key}"
            )

    sklearn_scaler = scaler_data[
        "scaler"
    ]

    feature_columns = list(
        scaler_data[
            "fitted_columns"
        ]
    )

    time_references = scaler_data[
        "time_references"
    ]

    print(
        f"\nScaler interne : "
        f"{type(sklearn_scaler)}"
    )

    print(
        f"Nombre de features : "
        f"{len(feature_columns)}"
    )

    # ========================================================
    # CHECK 68 FEATURES
    # ========================================================

    if len(feature_columns) != EXPECTED_FEATURE_COLUMNS:

        raise ValueError(
            f"Scaler invalide : "
            f"{len(feature_columns)} features "
            f"au lieu de "
            f"{EXPECTED_FEATURE_COLUMNS}."
        )

    print(
        "✓ Scaler TRAIN valide"
    )

    print(
        f"✓ {len(feature_columns)} features"
    )

    # ========================================================
    # DISPLAY FEATURES
    # ========================================================

    print(
        "\nFEATURES DU SCALER TRAIN :"
    )

    for i, column in enumerate(
        feature_columns,
        start=1
    ):

        marker = ""

        if column in NON_SCALED_COLUMNS:

            marker = " <-- NON SCALE"

        print(
            f"{i:02d}. {column}{marker}"
        )

    # ========================================================
    # CHECK NON-SCALED
    # ========================================================

    for column in NON_SCALED_COLUMNS:

        if column not in feature_columns:

            raise ValueError(
                f"{column} absent des "
                f"fitted_columns du scaler.pkl."
            )

    print(
        "\n✓ clinical_event présent"
    )

    print(
        "✓ clinical_event_time présent"
    )

    # ========================================================
    # CHECK TIME REFERENCES
    # ========================================================

    if not isinstance(
        time_references,
        dict
    ):

        raise TypeError(
            "time_references doit être un dictionnaire."
        )

    for column in TIME_COLUMNS:

        if column not in time_references:

            raise ValueError(
                f"Référence temporelle absente : "
                f"{column}"
            )

    print(
        "\n✓ time_references présentes"
    )

    print(
        f"✓ {len(time_references)} références temporelles"
    )

    # ========================================================
    # CHECK SCALER FEATURE NAMES
    # ========================================================

    if hasattr(
        sklearn_scaler,
        "feature_names_in_"
    ):

        scaler_feature_names = list(
            sklearn_scaler.feature_names_in_
        )

        if scaler_feature_names != feature_columns:

            raise ValueError(
                "\nL'ordre des features du scaler "
                "ne correspond pas.\n\n"
                f"fitted_columns :\n"
                f"{feature_columns}\n\n"
                f"feature_names_in_ :\n"
                f"{scaler_feature_names}"
            )

        print(
            "✓ Ordre vérifié avec "
            "scaler.feature_names_in_"
        )

    # ========================================================
    # CHECK SCALER DIMENSION
    # ========================================================

    if hasattr(
        sklearn_scaler,
        "n_features_in_"
    ):

        if (
            sklearn_scaler.n_features_in_
            != EXPECTED_FEATURE_COLUMNS
        ):

            raise ValueError(
                "Le scaler n'a pas "
                f"{EXPECTED_FEATURE_COLUMNS} features."
            )

    return (
        encoder_data,
        scaler_data,
        sklearn_scaler,
        feature_columns
    )


# ============================================================
# ENCODE CATEGORICAL COLUMNS
# ============================================================

def encode_categorical_columns(
    dataframe,
    encoder_data
):

    dataframe = dataframe.copy()

    print(
        "\n" + "=" * 70
    )

    print(
        "CATEGORICAL ENCODING"
    )

    print(
        "=" * 70
    )

    mappings = encoder_data[
        "category_mapping"
    ]

    # ========================================================
    # CHECK
    # ========================================================

    for column in CATEGORICAL_COLUMNS:

        if column not in dataframe.columns:

            raise ValueError(
                f"Colonne catégorielle absente : "
                f"{column}"
            )

        if column not in mappings:

            raise ValueError(
                f"Mapping absent dans encoder.pkl : "
                f"{column}"
            )

    # ========================================================
    # ENCODING
    # ========================================================

    for column in CATEGORICAL_COLUMNS:

        mapping = mappings[column]

        values = (
            dataframe[column]
            .fillna("Unknown")
            .astype(str)
        )

        # ====================================================
        # CLINICAL EVENT
        # ====================================================

        if column == EVENT_TARGET:

            unknown = sorted(
                set(values)
                - set(mapping.keys())
            )

            if unknown:

                raise ValueError(
                    "\n"
                    f"Événements inconnus dans "
                    f"{column} : {unknown}\n\n"
                    "Ces événements n'existent pas "
                    "dans TRAIN."
                )

            dataframe[column] = (
                values
                .map(mapping)
                .astype(float)
            )

            print(
                f"✓ {column} encodé"
            )

            unique_values = sorted(
                dataframe[column]
                .dropna()
                .unique()
            )

            print(
                f"  Valeurs : {unique_values}"
            )

            continue

        # ====================================================
        # OTHER CATEGORICALS
        # ====================================================

        unknown = sorted(
            set(values)
            - set(mapping.keys())
        )

        if unknown:

            print(
                f"\n⚠ {column} : "
                f"{len(unknown)} catégories inconnues"
            )

            for value in unknown[:20]:

                print(
                    f"   {value}"
                )

            # ------------------------------------------------
            # FALLBACK
            # ------------------------------------------------

            if "Other" in mapping:

                fallback_code = mapping[
                    "Other"
                ]

            elif "Unknown" in mapping:

                fallback_code = mapping[
                    "Unknown"
                ]

            else:

                fallback_code = (
                    max(mapping.values()) + 1
                )

            dataframe[column] = (
                values
                .map(mapping)
                .fillna(fallback_code)
            )

            print(
                f"   → fallback code : "
                f"{fallback_code}"
            )

        else:

            dataframe[column] = (
                values.map(mapping)
            )

        dataframe[column] = (
            dataframe[column]
            .astype(float)
        )

        print(
            f"✓ {column}"
        )

    return dataframe


# ============================================================
# TIME CONVERSION
# ============================================================

def convert_time_columns(
    dataframe,
    scaler_data
):

    dataframe = dataframe.copy()

    print(
        "\n" + "=" * 70
    )

    print(
        "TIME CONVERSION"
    )

    print(
        "=" * 70
    )

    references = scaler_data[
        "time_references"
    ]

    for column in TIME_COLUMNS:

        if column not in dataframe.columns:

            raise ValueError(
                f"Colonne temporelle absente : "
                f"{column}"
            )

        if column not in references:

            raise ValueError(
                f"Référence temporelle absente : "
                f"{column}"
            )

        print(
            f"\n→ {column}"
        )

        # ====================================================
        # PARSE
        # ====================================================

        parsed = pd.to_datetime(
            dataframe[column],
            errors="coerce"
        )

        valid_count = int(
            parsed.notna().sum()
        )

        invalid_count = int(
            parsed.isna().sum()
        )

        # ====================================================
        # REFERENCE
        # ====================================================

        reference = pd.to_datetime(
            references[column]
        )

        # ====================================================
        # RELATIVE SECONDS
        # ====================================================

        relative_seconds = (
            parsed - reference
        ).dt.total_seconds()

        dataframe[column] = (
            relative_seconds
        )

        print(
            f"   Dates valides : "
            f"{valid_count}"
        )

        print(
            f"   Dates absentes : "
            f"{invalid_count}"
        )

        valid_values = (
            relative_seconds
            .dropna()
        )

        if len(valid_values) > 0:

            print(
                f"   Relative min : "
                f"{valid_values.min()}"
            )

            print(
                f"   Relative max : "
                f"{valid_values.max()}"
            )

    print(
        "\n✓ Conversion temporelle terminée"
    )

    return dataframe


# ============================================================
# VALIDATE CLINICAL EVENT
# ============================================================

def validate_event_target(
    dataframe,
    dataset_name
):

    print(
        "\n" + "=" * 70
    )

    print(
        "CHECK CLINICAL EVENT"
    )

    print(
        "=" * 70
    )

    values = (
        dataframe[EVENT_TARGET]
        .dropna()
    )

    numeric_values = pd.to_numeric(
        values,
        errors="coerce"
    )

    if numeric_values.isna().any():

        raise ValueError(
            f"{dataset_name} : "
            "clinical_event contient des "
            "valeurs non numériques."
        )

    # ========================================================
    # INTEGER CHECK
    # ========================================================

    if not np.allclose(
        numeric_values,
        np.round(numeric_values)
    ):

        raise ValueError(
            f"{dataset_name} : "
            "clinical_event contient des "
            "valeurs non entières."
        )

    integer_values = (
        numeric_values
        .astype(int)
    )

    unique_values = sorted(
        integer_values.unique()
    )

    print(
        f"Valeurs trouvées : "
        f"{unique_values}"
    )

    # ========================================================
    # RANGE
    # ========================================================

    invalid = [
        value
        for value in unique_values
        if (
            value < EXPECTED_EVENT_MIN
            or
            value > EXPECTED_EVENT_MAX
        )
    ]

    if invalid:

        raise ValueError(
            f"{dataset_name} : "
            f"clinical_event contient des "
            f"labels invalides : {invalid}\n"
            "Labels attendus : 0..5"
        )

    # ========================================================
    # RESTORE INTEGER
    # ========================================================

    dataframe[EVENT_TARGET] = (
        integer_values
    )

    print(
        f"✓ Labels entiers : "
        f"{unique_values}"
    )

    print(
        "\nDistribution :"
    )

    print(
        dataframe[
            EVENT_TARGET
        ]
        .value_counts()
        .sort_index()
    )

    return dataframe


# ============================================================
# VALIDATE CLINICAL EVENT TIME
# ============================================================

def validate_event_time(
    dataframe,
    dataset_name
):

    print(
        "\n" + "=" * 70
    )

    print(
        "CHECK CLINICAL EVENT TIME"
    )

    print(
        "=" * 70
    )

    values = pd.to_numeric(
        dataframe[TIME_TARGET],
        errors="coerce"
    )

    if values.isna().any():

        raise ValueError(
            f"{dataset_name} : "
            "clinical_event_time contient "
            "des NaN après conversion."
        )

    if not np.isfinite(
        values.to_numpy()
    ).all():

        raise ValueError(
            f"{dataset_name} : "
            "clinical_event_time contient "
            "des Inf."
        )

    dataframe[TIME_TARGET] = values

    print(
        f"Min : {values.min()}"
    )

    print(
        f"Max : {values.max()}"
    )

    print(
        "✓ clinical_event_time en secondes"
    )

    print(
        "✓ clinical_event_time NON scalé"
    )

    return dataframe


# ============================================================
# SCALE FEATURES
# ============================================================

def scale_features(
    dataframe,
    sklearn_scaler,
    feature_columns,
    dataset_name
):

    dataframe = dataframe.copy()

    print(
        "\n" + "=" * 70
    )

    print(
        "SCALING"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # CHECK FEATURES
    # ========================================================

    missing = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing:

        raise ValueError(
            f"Features manquantes : {missing}"
        )

    print(
        f"Features totales : "
        f"{len(feature_columns)}"
    )

    scaled_columns = [
        column
        for column in feature_columns
        if column not in NON_SCALED_COLUMNS
    ]

    print(
        f"Features scalées : "
        f"{len(scaled_columns)}"
    )

    print(
        f"Features non scalées : "
        f"{NON_SCALED_COLUMNS}"
    )

    # ========================================================
    # SAVE TARGETS
    # ========================================================

    original_event = (
        dataframe[
            EVENT_TARGET
        ].copy()
    )

    original_event_time = (
        dataframe[
            TIME_TARGET
        ].copy()
    )

    # ========================================================
    # PREPARE EXACT 68 FEATURES
    # ========================================================

    feature_values = dataframe[
        feature_columns
    ].copy()

    # ========================================================
    # NUMERIC
    # ========================================================

    print(
        "\nConversion numérique..."
    )

    for column in feature_columns:

        feature_values[column] = pd.to_numeric(
            feature_values[column],
            errors="coerce"
        )

    # ========================================================
    # NAN
    # ========================================================

    nan_before = int(
        feature_values
        .isna()
        .sum()
        .sum()
    )

    print(
        f"NaN avant scaling : "
        f"{nan_before}"
    )

    if nan_before > 0:

        for column in feature_columns:

            if column in NON_SCALED_COLUMNS:

                if feature_values[
                    column
                ].isna().any():

                    raise ValueError(
                        f"{column} contient des NaN."
                    )

            else:

                feature_values[column] = (
                    feature_values[column]
                    .fillna(0.0)
                )

        print(
            "✓ NaN des features scalées "
            "remplacés par 0.0"
        )

    else:

        print(
            "✓ Aucun NaN"
        )

    # ========================================================
    # INF
    # ========================================================

    values_before_scaling = (
        feature_values.to_numpy(
            dtype=np.float64
        )
    )

    if not np.isfinite(
        values_before_scaling
    ).all():

        raise ValueError(
            "NaN ou Inf détecté avant scaling."
        )

    print(
        "✓ Aucune valeur Inf"
    )

    # ========================================================
    # SCALER TRANSFORM
    # ========================================================

    print(
        "\n→ scaler.transform()"
    )

    print(
        "→ FIT interdit sur Validation/Test"
    )

    # ========================================================
    # EXACT 68 COLUMNS
    # ========================================================

    scaled_values = (
        sklearn_scaler.transform(
            feature_values
        )
    )

    if not np.isfinite(
        scaled_values
    ).all():

        raise ValueError(
            "NaN ou Inf après scaling."
        )

    # ========================================================
    # DATAFRAME
    # ========================================================

    scaled_dataframe = pd.DataFrame(
        scaled_values,
        columns=feature_columns,
        index=dataframe.index
    )

    # ========================================================
    # RESTORE TARGETS
    # ========================================================

    scaled_dataframe[
        EVENT_TARGET
    ] = original_event.values

    scaled_dataframe[
        TIME_TARGET
    ] = original_event_time.values

    # ========================================================
    # REINJECT
    # ========================================================

    dataframe.loc[
        :,
        feature_columns
    ] = scaled_dataframe[
        feature_columns
    ]

    # ========================================================
    # EVENT INTEGER
    # ========================================================

    event_values = (
        dataframe[
            EVENT_TARGET
        ].to_numpy()
    )

    if not np.allclose(
        event_values,
        np.round(event_values)
    ):

        raise ValueError(
            "clinical_event a été modifié "
            "pendant le scaling."
        )

    dataframe[
        EVENT_TARGET
    ] = (
        np.round(event_values)
        .astype(int)
    )

    # ========================================================
    # EVENT TIME
    # ========================================================

    event_time_values = pd.to_numeric(
        dataframe[
            TIME_TARGET
        ],
        errors="coerce"
    ).to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(
        event_time_values
    ).all():

        raise ValueError(
            "clinical_event_time contient "
            "des valeurs invalides."
        )

    print(
        "\n✓ transform() utilisé"
    )

    print(
        "✓ Aucun fit()"
    )

    print(
        "✓ Scaler appris uniquement sur TRAIN"
    )

    print(
        "✓ 66 features réellement scalées"
    )

    print(
        "✓ clinical_event NON scalé"
    )

    print(
        "✓ clinical_event_time NON scalé"
    )

    return dataframe


# ============================================================
# FINAL CHECK
# ============================================================

def final_check(
    dataframe,
    feature_columns,
    dataset_name
):

    print(
        "\n" + "=" * 70
    )

    print(
        f"FINAL CHECK - {dataset_name.upper()}"
    )

    print(
        "=" * 70
    )

    # ========================================================
    # SHAPE
    # ========================================================

    if dataframe.shape[1] != EXPECTED_TOTAL_COLUMNS:

        raise ValueError(
            f"{dataset_name} : "
            f"{dataframe.shape[1]} colonnes "
            f"au lieu de "
            f"{EXPECTED_TOTAL_COLUMNS}"
        )

    print(
        f"✓ {EXPECTED_TOTAL_COLUMNS} colonnes"
    )

    # ========================================================
    # IDS
    # ========================================================

    for column in ID_COLUMNS:

        if column not in dataframe.columns:

            raise ValueError(
                f"ID absent : {column}"
            )

    print(
        "✓ subject_id présent"
    )

    print(
        "✓ hadm_id présent"
    )

    # ========================================================
    # FEATURES
    # ========================================================

    actual_features = [
        column
        for column in dataframe.columns
        if column not in ID_COLUMNS
    ]

    if len(actual_features) != EXPECTED_FEATURE_COLUMNS:

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{len(actual_features)}"
        )

    print(
        f"✓ {EXPECTED_FEATURE_COLUMNS} features"
    )

    # ========================================================
    # EXACT ORDER
    # ========================================================

    expected_order = (
        ID_COLUMNS
        + feature_columns
    )

    if list(
        dataframe.columns
    ) != expected_order:

        raise ValueError(
            "\nOrdre final incorrect.\n\n"
            f"Attendu :\n{expected_order}\n\n"
            f"Obtenu :\n{list(dataframe.columns)}"
        )

    print(
        "✓ Ordre exact des 68 features"
    )

    # ========================================================
    # EVENT
    # ========================================================

    event_values = (
        dataframe[
            EVENT_TARGET
        ]
        .dropna()
        .to_numpy()
    )

    if not np.allclose(
        event_values,
        np.round(event_values)
    ):

        raise ValueError(
            "clinical_event contient des "
            "valeurs non entières."
        )

    event_values = (
        np.round(event_values)
        .astype(int)
    )

    if not np.all(
        (event_values >= 0)
        &
        (event_values <= 5)
    ):

        raise ValueError(
            "clinical_event contient des "
            "valeurs hors de 0..5."
        )

    print(
        "✓ clinical_event = labels entiers 0..5"
    )

    # ========================================================
    # EVENT TIME
    # ========================================================

    event_time = pd.to_numeric(
        dataframe[
            TIME_TARGET
        ],
        errors="coerce"
    )

    if event_time.isna().any():

        raise ValueError(
            "clinical_event_time contient des NaN."
        )

    if not np.isfinite(
        event_time.to_numpy()
    ).all():

        raise ValueError(
            "clinical_event_time contient des Inf."
        )

    print(
        "✓ clinical_event_time en secondes"
    )

    # ========================================================
    # NAN
    # ========================================================

    feature_values = dataframe[
        feature_columns
    ]

    nan_count = int(
        feature_values
        .isna()
        .sum()
        .sum()
    )

    if nan_count != 0:

        raise ValueError(
            f"Il reste {nan_count} NaN "
            "dans les features."
        )

    print(
        "✓ Aucun NaN dans les features"
    )

    # ========================================================
    # INF
    # ========================================================

    numeric_features = (
        feature_values
        .to_numpy(
            dtype=np.float64
        )
    )

    if not np.isfinite(
        numeric_features
    ).all():

        raise ValueError(
            "Inf détecté dans les features."
        )

    print(
        "✓ Aucun Inf"
    )

    # ========================================================
    # RANGE SCALED FEATURES
    # ========================================================

    scaled_columns = [
        column
        for column in feature_columns
        if column not in NON_SCALED_COLUMNS
    ]

    scaled_values = (
        dataframe[
            scaled_columns
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    minimum = float(
        scaled_values.min()
    )

    maximum = float(
        scaled_values.max()
    )

    print(
        f"\nMin global des 66 features "
        f"scalées : {minimum}"
    )

    print(
        f"Max global des 66 features "
        f"scalées : {maximum}"
    )

    if minimum < 0 or maximum > 1:

        print(
            "\n⚠ Certaines valeurs scalées "
            "sont hors [0,1]."
        )

        print(
            "C'est normal si Validation/Test "
            "contient des valeurs hors des "
            "bornes observées dans TRAIN."
        )

        print(
            "Aucun clipping n'est effectué."
        )

    else:

        print(
            "✓ 66 features scalées dans [0,1]"
        )

    # ========================================================
    # TARGET DISTRIBUTION
    # ========================================================

    print(
        "\nDistribution clinical_event :"
    )

    print(
        dataframe[
            EVENT_TARGET
        ]
        .value_counts()
        .sort_index()
    )

    # ========================================================
    # EVENT TIME
    # ========================================================

    print(
        "\nclinical_event_time :"
    )

    print(
        f"Min : {event_time.min()}"
    )

    print(
        f"Max : {event_time.max()}"
    )

    print(
        "\n✓ DATASET VALIDE"
    )

    return dataframe


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    input_path,
    output_path,
    dataset_name,
    encoder_data,
    scaler_data,
    sklearn_scaler,
    feature_columns
):

    print(
        "\n\n" + "#" * 70
    )

    print(
        f"PROCESSING {dataset_name.upper()}"
    )

    print(
        "#" * 70
    )

    # ========================================================
    # LOAD
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        f"LOADING {dataset_name.upper()}"
    )

    print(
        "=" * 70
    )

    print(
        f"\nInput : {input_path}"
    )

    if not input_path.exists():

        raise FileNotFoundError(
            f"Fichier introuvable :\n"
            f"{input_path}"
        )

    df = pd.read_csv(
        input_path
    )

    print(
        f"Shape originale : {df.shape}"
    )

    # ========================================================
    # INPUT ORIGINAL
    # ========================================================

    if input_path.name.endswith(
        "_preprocessed.csv"
    ):

        raise ValueError(
            "\nLe fichier d'entrée semble "
            "déjà préprocessé."
        )

    # ========================================================
    # 70 COLUMNS
    # ========================================================

    if df.shape[1] != EXPECTED_TOTAL_COLUMNS:

        raise ValueError(
            f"{dataset_name} doit contenir "
            f"{EXPECTED_TOTAL_COLUMNS} colonnes. "
            f"Reçu : {df.shape[1]}"
        )

    print(
        f"✓ {EXPECTED_TOTAL_COLUMNS} colonnes"
    )

    # ========================================================
    # IDS
    # ========================================================

    for column in ID_COLUMNS:

        if column not in df.columns:

            raise ValueError(
                f"ID absent : {column}"
            )

    print(
        "✓ 2 IDs présents"
    )

    # ========================================================
    # TARGETS
    # ========================================================

    if EVENT_TARGET not in df.columns:

        raise ValueError(
            "clinical_event absent."
        )

    if TIME_TARGET not in df.columns:

        raise ValueError(
            "clinical_event_time absent."
        )

    print(
        "✓ clinical_event présent"
    )

    print(
        "✓ clinical_event_time présent"
    )

    # ========================================================
    # TIME COLUMNS
    # ========================================================

    for column in TIME_COLUMNS:

        if column not in df.columns:

            raise ValueError(
                f"TIME COLUMN absente : "
                f"{column}"
            )

    print(
        "✓ 7 TIME_COLUMNS présentes"
    )

    # ========================================================
    # ENCODING
    # ========================================================

    df = encode_categorical_columns(
        dataframe=df,
        encoder_data=encoder_data
    )

    # ========================================================
    # TIME
    # ========================================================

    df = convert_time_columns(
        dataframe=df,
        scaler_data=scaler_data
    )

    # ========================================================
    # EVENT CHECK
    # ========================================================

    df = validate_event_target(
        dataframe=df,
        dataset_name=dataset_name
    )

    # ========================================================
    # EVENT TIME CHECK
    # ========================================================

    df = validate_event_time(
        dataframe=df,
        dataset_name=dataset_name
    )

    # ========================================================
    # FEATURE CHECK
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "FEATURE CHECK"
    )

    print(
        "=" * 70
    )

    missing_features = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Features manquantes : "
            f"{missing_features}"
        )

    print(
        f"✓ {len(feature_columns)} features présentes"
    )

    # ========================================================
    # SCALING
    # ========================================================

    df = scale_features(
        dataframe=df,
        sklearn_scaler=sklearn_scaler,
        feature_columns=feature_columns,
        dataset_name=dataset_name
    )

    # ========================================================
    # FORCE FINAL ORDER
    # ========================================================

    expected_order = (
        ID_COLUMNS
        + feature_columns
    )

    df = df[
        expected_order
    ]

    # ========================================================
    # FINAL CHECK
    # ========================================================

    df = final_check(
        dataframe=df,
        feature_columns=feature_columns,
        dataset_name=dataset_name
    )

    # ========================================================
    # SAVE
    # ========================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "SAVING"
    )

    print(
        "=" * 70
    )

    try:

        df.to_csv(
            output_path,
            index=False
        )

    except PermissionError:

        raise PermissionError(
            "\n\n"
            "==================================================\n"
            "ERREUR DE PERMISSION\n"
            "==================================================\n\n"
            f"Impossible d'écrire :\n"
            f"{output_path}\n\n"
            "Le fichier est probablement ouvert "
            "dans Excel, LibreOffice, VS Code "
            "ou un autre programme.\n\n"
            "Fermez le fichier puis relancez "
            "le script.\n"
        )

    print(
        f"✓ Fichier sauvegardé :"
    )

    print(
        f"  {output_path}"
    )

    print(
        f"Shape finale : {df.shape}"
    )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n" + "#" * 70
    )

    print(
        "PREPROCESS VALIDATION + TEST"
    )

    print(
        "#" * 70
    )

    print(
        "\nRÈGLES :"
    )

    print(
        "✓ Encoder appris uniquement sur TRAIN"
    )

    print(
        "✓ Scaler appris uniquement sur TRAIN"
    )

    print(
        "✓ Aucun fit sur Validation"
    )

    print(
        "✓ Aucun fit sur Test"
    )

    print(
        "✓ clinical_event = labels 0..5"
    )

    print(
        "✓ clinical_event NON scalé"
    )

    print(
        "✓ clinical_event_time = secondes relatives"
    )

    print(
        "✓ clinical_event_time NON scalé"
    )

    print(
        "✓ 66 autres features scalées"
    )

    print(
        "✓ 68 features conservées"
    )

    print(
        "✓ 2 IDs conservés"
    )

    print(
        "✓ 70 colonnes finales"
    )

    print(
        "✓ Aucun Sequence Builder"
    )

    # ========================================================
    # LOAD TRAIN ARTIFACTS
    # ========================================================

    (
        encoder_data,
        scaler_data,
        sklearn_scaler,
        feature_columns
    ) = load_artifacts()

    # ========================================================
    # VALIDATION
    # ========================================================

    validation_df = process_dataset(
        input_path=VALIDATION_INPUT,
        output_path=VALIDATION_OUTPUT,
        dataset_name="VALIDATION",
        encoder_data=encoder_data,
        scaler_data=scaler_data,
        sklearn_scaler=sklearn_scaler,
        feature_columns=feature_columns
    )

    # ========================================================
    # TEST
    # ========================================================

    test_df = process_dataset(
        input_path=TEST_INPUT,
        output_path=TEST_OUTPUT,
        dataset_name="TEST",
        encoder_data=encoder_data,
        scaler_data=scaler_data,
        sklearn_scaler=sklearn_scaler,
        feature_columns=feature_columns
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n" + "#" * 70
    )

    print(
        "PREPROCESSING TERMINÉ"
    )

    print(
        "#" * 70
    )

    print(
        f"\nVALIDATION : {validation_df.shape}"
    )

    print(
        f"TEST       : {test_df.shape}"
    )

    print(
        "\n✓ Encoder TRAIN utilisé"
    )

    print(
        "✓ Scaler TRAIN utilisé"
    )

    print(
        "✓ Aucun fit sur Validation"
    )

    print(
        "✓ Aucun fit sur Test"
    )

    print(
        "✓ 68 features conservées"
    )

    print(
        "✓ 66 features réellement scalées"
    )

    print(
        "✓ clinical_event encodé mais NON scalé"
    )

    print(
        "✓ clinical_event_time converti en secondes "
        "mais NON scalé"
    )

    print(
        "✓ 7 TIME_COLUMNS conservées"
    )

    print(
        "✓ subject_id conservé"
    )

    print(
        "✓ hadm_id conservé"
    )

    print(
        "✓ Ordre des 68 features identique au TRAIN"
    )

    print(
        "✓ Aucun double preprocessing"
    )

    print(
        "\n✓ PRÊT POUR LE SEQUENCE BUILDER"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()