



from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

SEQUENCE_OUTPUT_DIR = DATA_DIR / "sequences"


# ============================================================
# INPUT DATA
# ============================================================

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


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 5

EXPECTED_TOTAL_COLUMNS = 70

EXPECTED_FEATURE_COLUMNS = 68

ID_COLUMNS = [
    "subject_id",
    "hadm_id"
]

EVENT_TARGET = "clinical_event"

TIME_TARGET = "clinical_event_time"


# ============================================================
# TIME INTERVAL CLASSES
# ============================================================
#
# IMPORTANT :
#
# Les seuils sont en secondes.
#
# 1 heure   = 3600
# 6 heures  = 21600
# 24 heures = 86400
# 3 jours   = 259200
# 7 jours   = 604800
# 30 jours  = 2592000
#
# Classes :
#
# 0 : < 1h
# 1 : 1h - 6h
# 2 : 6h - 24h
# 3 : 1j - 3j
# 4 : 3j - 7j
# 5 : 7j - 30j
# 6 : > 30j
#
# ============================================================

TIME_INTERVAL_LABELS = {
    0: "<1h",
    1: "1h-6h",
    2: "6h-24h",
    3: "1j-3j",
    4: "3j-7j",
    5: "7j-30j",
    6: ">30j"
}


TIME_INTERVAL_THRESHOLDS = np.array(
    [
        0,
        3600,
        21600,
        86400,
        259200,
        604800,
        2592000
    ],
    dtype=np.float64
)


# ============================================================
# TECHNICAL COLUMNS
# ============================================================

TECHNICAL_COLUMNS = [
    "sequence_length",
    "sequence_id",
    "source",
    "timestep"
]


# ============================================================
# 68 FEATURES
# ============================================================

FEATURE_COLUMNS = [

    "nb_diagnoses",
    "diabetes_mellitus",
    "hypertension",
    "heart_failure",
    "ischemic_heart_disease",
    "cerebrovascular_disease",
    "chronic_kidney_disease",
    "copd",
    "asthma",
    "chronic_liver_disease",
    "cancer",
    "hyperlipidemia",
    "alzheimer_disease",
    "parkinson_disease",
    "osteoporosis",
    "inflammatory_bowel_disease",
    "has_chronic_disease",
    "nb_chronic_diseases",

    "nb_procedures",
    "major_surgery",
    "cardiac_procedure",
    "respiratory_procedure",
    "digestive_procedure",
    "neurological_procedure",
    "renal_procedure",
    "blood_transfusion",

    "nb_prescriptions",
    "prescription_duration",
    "nb_routes",
    "prescription_starttime",
    "prescription_stoptime",

    "antibiotics_prescription",
    "insulin_prescription",
    "anticoagulants_prescription",
    "vasopressors_prescription",
    "opioids_prescription",
    "antihypertensives_prescription",
    "diuretics_prescription",
    "steroids_prescription",

    "nb_medication_administrations",
    "first_administration_time",
    "last_administration_time",

    "nb_transfers",
    "first_careunit",
    "last_careunit",
    "total_transfer_duration",
    "nb_service_diff",
    "first_service",
    "last_service",

    "nb_lab_events",
    "nb_abnormal_results",
    "lab_time",
    "nb_priority_tests",
    "nb_renal_function_tests",
    "nb_electrolytes_tests",
    "nb_hematology_tests",
    "nb_coagulation_tests",
    "nb_liver_function_tests",
    "nb_infection_tests",
    "nb_metabolism_tests",

    "nb_hcpcs",
    "primary_hcpcs",
    "hcpcs_time",

    "gender",
    "anchor_age",

    # --------------------------------------------------------
    # IMPORTANT :
    # Ces colonnes restent dans les FEATURES.
    #
    # Dans X elles représentent uniquement les événements
    # déjà observés dans l'historique.
    #
    # Elles ne représentent jamais la cible future.
    # --------------------------------------------------------

    "clinical_event",
    "clinical_event_time",
    "event_order"
]


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

X_DIR = SEQUENCE_OUTPUT_DIR / "X"

Y_EVENT_DIR = SEQUENCE_OUTPUT_DIR / "y_event"

Y_TIME_DIR = SEQUENCE_OUTPUT_DIR / "y_time"

Y_TIME_CLASS_DIR = SEQUENCE_OUTPUT_DIR / "y_time_class"

MASK_DIR = SEQUENCE_OUTPUT_DIR / "mask"

SUBJECT_DIR = SEQUENCE_OUTPUT_DIR / "subject_ids"

HADM_DIR = SEQUENCE_OUTPUT_DIR / "hadm_ids"


# ============================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================

def create_output_directories():

    directories = [
        X_DIR,
        Y_EVENT_DIR,
        Y_TIME_DIR,
        Y_TIME_CLASS_DIR,
        MASK_DIR,
        SUBJECT_DIR,
        HADM_DIR
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# CHECK CONFIGURATION
# ============================================================

def check_configuration():

    print("\n" + "=" * 70)
    print("CHECK CONFIGURATION")
    print("=" * 70)

    if SEQUENCE_LENGTH <= 0:

        raise ValueError(
            "SEQUENCE_LENGTH doit être > 0."
        )

    print(
        f"✓ Sequence length : {SEQUENCE_LENGTH}"
    )

    if len(FEATURE_COLUMNS) != EXPECTED_FEATURE_COLUMNS:

        raise ValueError(
            f"FEATURE_COLUMNS contient "
            f"{len(FEATURE_COLUMNS)} colonnes. "
            f"Attendu : {EXPECTED_FEATURE_COLUMNS}."
        )

    print(
        f"✓ Features        : {EXPECTED_FEATURE_COLUMNS}"
    )

    if (
        len(ID_COLUMNS)
        + len(FEATURE_COLUMNS)
        != EXPECTED_TOTAL_COLUMNS
    ):

        raise ValueError(
            "2 IDs + 68 features != 70 colonnes."
        )

    print(
        f"✓ Total columns   : {EXPECTED_TOTAL_COLUMNS}"
    )

    print(
        f"✓ IDs             : {ID_COLUMNS}"
    )

    print(
        f"✓ Event target    : {EVENT_TARGET}"
    )

    print(
        f"✓ Time target     : {TIME_TARGET}"
    )

    print(
        "✓ Aucun nombre maximal d'événements"
    )

    print(
        "✓ Aucun encoding"
    )

    print(
        "✓ Aucun scaling"
    )

    print(
        "✓ Aucun fit"
    )

    print(
        "\nTime interval classes :"
    )

    for class_id, label in TIME_INTERVAL_LABELS.items():

        print(
            f"  {class_id} : {label}"
        )


# ============================================================
# CONVERT TIME DELTA TO CLASS
# ============================================================

def time_to_class(time_seconds):

    """
    Convertit un délai en secondes vers une classe temporelle.

    0 : <1h
    1 : 1h-6h
    2 : 6h-24h
    3 : 1j-3j
    4 : 3j-7j
    5 : 7j-30j
    6 : >30j
    """

    if not np.isfinite(time_seconds):

        raise ValueError(
            f"Temps invalide : {time_seconds}"
        )

    if time_seconds < 0:

        raise ValueError(
            f"Temps négatif : {time_seconds}"
        )

    if time_seconds < 3600:

        return 0

    elif time_seconds < 21600:

        return 1

    elif time_seconds < 86400:

        return 2

    elif time_seconds < 259200:

        return 3

    elif time_seconds < 604800:

        return 4

    elif time_seconds < 2592000:

        return 5

    else:

        return 6


# ============================================================
# REMOVE TECHNICAL COLUMNS
# ============================================================

def remove_technical_columns(
    dataframe,
    dataset_name
):

    dataframe = dataframe.copy()

    print("\n" + "=" * 70)
    print(f"TECHNICAL COLUMNS - {dataset_name}")
    print("=" * 70)

    removed = []

    for column in TECHNICAL_COLUMNS:

        if column in dataframe.columns:

            dataframe = dataframe.drop(
                columns=[column]
            )

            removed.append(column)

            print(
                f"✓ Supprimée : {column}"
            )

    if len(removed) == 0:

        print(
            "✓ Aucune colonne technique à supprimer"
        )

    else:

        print(
            f"\n✓ {len(removed)} colonne(s) supprimée(s)"
        )

    print(
        f"Shape après suppression : "
        f"{dataframe.shape}"
    )

    return dataframe


# ============================================================
# CHECK DATASET
# ============================================================

def check_dataset(
    dataframe,
    dataset_name
):

    print("\n" + "=" * 70)
    print(f"CHECK DATASET - {dataset_name}")
    print("=" * 70)

    print(
        f"Shape : {dataframe.shape}"
    )

    # --------------------------------------------------------
    # Columns
    # --------------------------------------------------------

    if dataframe.shape[1] != EXPECTED_TOTAL_COLUMNS:

        print("\nColonnes présentes :")
        print(list(dataframe.columns))

        raise ValueError(
            f"{dataset_name} : "
            f"{dataframe.shape[1]} colonnes trouvées. "
            f"Attendu : {EXPECTED_TOTAL_COLUMNS}."
        )

    print(
        f"✓ {EXPECTED_TOTAL_COLUMNS} colonnes"
    )

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    for column in ID_COLUMNS:

        if column not in dataframe.columns:

            raise ValueError(
                f"{dataset_name} : "
                f"ID absent : {column}"
            )

    print(
        "✓ IDs présents"
    )

    # --------------------------------------------------------
    # Targets
    # --------------------------------------------------------

    if EVENT_TARGET not in dataframe.columns:

        raise ValueError(
            f"{dataset_name} : "
            f"{EVENT_TARGET} absent."
        )

    if TIME_TARGET not in dataframe.columns:

        raise ValueError(
            f"{dataset_name} : "
            f"{TIME_TARGET} absent."
        )

    print(
        f"✓ {EVENT_TARGET}"
    )

    print(
        f"✓ {TIME_TARGET}"
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in dataframe.columns
    ]

    if missing_features:

        raise ValueError(
            f"{dataset_name} : "
            f"features manquantes :\n"
            f"{missing_features}"
        )

    print(
        f"✓ {EXPECTED_FEATURE_COLUMNS} features"
    )

    # --------------------------------------------------------
    # Exact order
    # --------------------------------------------------------

    expected_order = (
        ID_COLUMNS
        + FEATURE_COLUMNS
    )

    actual_order = list(
        dataframe.columns
    )

    if actual_order != expected_order:

        print("\nOrdre attendu :")
        print(expected_order)

        print("\nOrdre obtenu :")
        print(actual_order)

        raise ValueError(
            f"{dataset_name} : "
            "ordre des colonnes incorrect."
        )

    print(
        "✓ Ordre exact des colonnes"
    )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    feature_nan_count = int(
        dataframe[
            FEATURE_COLUMNS
        ]
        .isna()
        .sum()
        .sum()
    )

    if feature_nan_count > 0:

        raise ValueError(
            f"{dataset_name} : "
            f"{feature_nan_count} NaN dans les features."
        )

    print(
        "✓ Aucun NaN dans les features"
    )

    # --------------------------------------------------------
    # Event
    # --------------------------------------------------------

    event_values = pd.to_numeric(
        dataframe[EVENT_TARGET],
        errors="coerce"
    )

    if event_values.isna().any():

        raise ValueError(
            f"{dataset_name} : "
            f"{EVENT_TARGET} contient des valeurs "
            "non numériques."
        )

    dataframe[EVENT_TARGET] = event_values

    unique_events = sorted(
        event_values.unique().tolist()
    )

    print(
        "\nÉvénements détectés :"
    )

    print(
        unique_events
    )

    print(
        f"Nombre d'événements : "
        f"{len(unique_events)}"
    )

    # --------------------------------------------------------
    # Event integer check
    #
    # IMPORTANT :
    # Le builder ne fait PAS d'encoding.
    # --------------------------------------------------------

    if not np.allclose(
        event_values.to_numpy(),
        np.round(
            event_values.to_numpy()
        )
    ):

        raise ValueError(
            f"{dataset_name} : "
            f"{EVENT_TARGET} doit contenir "
            "des labels entiers."
        )

    # --------------------------------------------------------
    # Clinical event time
    # --------------------------------------------------------

    event_time = pd.to_numeric(
        dataframe[TIME_TARGET],
        errors="coerce"
    )

    if event_time.isna().any():

        raise ValueError(
            f"{dataset_name} : "
            f"{TIME_TARGET} contient des valeurs "
            "non numériques."
        )

    if not np.isfinite(
        event_time.to_numpy(
            dtype=np.float64
        )
    ).all():

        raise ValueError(
            f"{dataset_name} : "
            f"{TIME_TARGET} contient NaN ou Inf."
        )

    dataframe[TIME_TARGET] = event_time

    print(
        "✓ clinical_event_time numérique"
    )

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    for column in ID_COLUMNS:

        if dataframe[column].isna().any():

            raise ValueError(
                f"{dataset_name} : "
                f"{column} contient des NaN."
            )

    print(
        "✓ IDs valides"
    )

    return dataframe


# ============================================================
# SORT DATASET
# ============================================================

def sort_dataset(
    dataframe,
    dataset_name
):

    dataframe = dataframe.copy()

    print("\n" + "=" * 70)
    print(f"SORTING - {dataset_name}")
    print("=" * 70)

    if "event_order" not in dataframe.columns:

        raise ValueError(
            f"{dataset_name} : "
            "event_order absent."
        )

    dataframe = dataframe.sort_values(
        by=[
            "hadm_id",
            "clinical_event_time",
            "event_order"
        ],
        kind="mergesort"
    ).reset_index(
        drop=True
    )

    print(
        "✓ Tri : hadm_id → clinical_event_time → event_order"
    )

    print(
        "✓ Tri chronologique terminé"
    )

    return dataframe


# ============================================================
# BUILD ONE HADM
# ============================================================

def build_sequences_for_hadm(
    dataframe
):

    values = dataframe[
        FEATURE_COLUMNS
    ].to_numpy(
        dtype=np.float32
    )

    events = dataframe[
        EVENT_TARGET
    ].to_numpy(
        dtype=np.int64
    )

    times = dataframe[
        TIME_TARGET
    ].to_numpy(
        dtype=np.float64
    )

    subject_id = dataframe[
        "subject_id"
    ].iloc[0]

    hadm_id = dataframe[
        "hadm_id"
    ].iloc[0]

    number_of_events = len(dataframe)

    # --------------------------------------------------------
    # Moins de 2 événements
    # --------------------------------------------------------

    if number_of_events < 2:

        return (
            [],
            [],
            [],
            [],
            [],
            [],
            []
        )

    X_list = []

    y_event_list = []

    y_time_list = []

    y_time_class_list = []

    mask_list = []

    subject_list = []

    hadm_list = []

    # --------------------------------------------------------
    # TARGET INDEX
    #
    # target_index = prochain événement
    #
    # historique = événements précédents
    # --------------------------------------------------------

    for target_index in range(
        1,
        number_of_events
    ):

        # ----------------------------------------------------
        # Historique maximal de 5 événements
        # ----------------------------------------------------

        history_start = max(
            0,
            target_index - SEQUENCE_LENGTH
        )

        history_end = target_index

        history = values[
            history_start:history_end
        ]

        history_length = len(history)

        # ----------------------------------------------------
        # Séquence avec padding à gauche
        # ----------------------------------------------------

        sequence = np.zeros(
            (
                SEQUENCE_LENGTH,
                EXPECTED_FEATURE_COLUMNS
            ),
            dtype=np.float32
        )

        mask = np.zeros(
            SEQUENCE_LENGTH,
            dtype=np.float32
        )

        padding_length = (
            SEQUENCE_LENGTH
            - history_length
        )

        sequence[
            padding_length:
        ] = history

        mask[
            padding_length:
        ] = 1.0

        # ----------------------------------------------------
        # TARGET EVENT
        #
        # IMPORTANT :
        #
        # sequence contient uniquement :
        #
        # E1 ... E(i-1)
        #
        # y_event contient :
        #
        # Ei
        # ----------------------------------------------------

        target_event = events[
            target_index
        ]

        # ----------------------------------------------------
        # TARGET TIME
        #
        # délai entre l'événement précédent
        # et l'événement cible
        # ----------------------------------------------------

        previous_time = times[
            target_index - 1
        ]

        target_time = times[
            target_index
        ]

        time_delta = (
            target_time
            - previous_time
        )

        if not np.isfinite(
            time_delta
        ):

            raise ValueError(
                f"Time delta invalide : "
                f"hadm_id={hadm_id}, "
                f"target_index={target_index}"
            )

        if time_delta < 0:

            raise ValueError(
                f"Time delta négatif : "
                f"hadm_id={hadm_id}, "
                f"target_index={target_index}\n"
                f"previous={previous_time}\n"
                f"target={target_time}"
            )

        # ----------------------------------------------------
        # TIME CLASS
        # ----------------------------------------------------

        target_time_class = time_to_class(
            time_delta
        )

        # ----------------------------------------------------
        # STORE
        # ----------------------------------------------------

        X_list.append(
            sequence
        )

        y_event_list.append(
            target_event
        )

        y_time_list.append(
            time_delta
        )

        y_time_class_list.append(
            target_time_class
        )

        mask_list.append(
            mask
        )

        subject_list.append(
            subject_id
        )

        hadm_list.append(
            hadm_id
        )

    return (
        X_list,
        y_event_list,
        y_time_list,
        y_time_class_list,
        mask_list,
        subject_list,
        hadm_list
    )


# ============================================================
# BUILD ALL SEQUENCES
# ============================================================

def build_sequences(
    dataframe,
    dataset_name
):

    print("\n" + "=" * 70)
    print(f"BUILDING SEQUENCES - {dataset_name}")
    print("=" * 70)

    X_all = []

    y_event_all = []

    y_time_all = []

    y_time_class_all = []

    mask_all = []

    subject_all = []

    hadm_all = []

    number_of_hadm = dataframe[
        "hadm_id"
    ].nunique()

    print(
        f"\nNombre de HADM : {number_of_hadm}"
    )

    # --------------------------------------------------------
    # Chaque HADM = trajectoire indépendante
    # --------------------------------------------------------

    grouped = dataframe.groupby(
        "hadm_id",
        sort=False
    )

    for hadm_id, group in grouped:

        result = build_sequences_for_hadm(
            group
        )

        (
            X_list,
            y_event_list,
            y_time_list,
            y_time_class_list,
            mask_list,
            subject_list,
            hadm_list
        ) = result

        X_all.extend(
            X_list
        )

        y_event_all.extend(
            y_event_list
        )

        y_time_all.extend(
            y_time_list
        )

        y_time_class_all.extend(
            y_time_class_list
        )

        mask_all.extend(
            mask_list
        )

        subject_all.extend(
            subject_list
        )

        hadm_all.extend(
            hadm_list
        )

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    if len(X_all) == 0:

        raise ValueError(
            f"{dataset_name} : "
            "aucune séquence créée."
        )

    # --------------------------------------------------------
    # Convert numpy
    # --------------------------------------------------------

    X = np.asarray(
        X_all,
        dtype=np.float32
    )

    y_event = np.asarray(
        y_event_all,
        dtype=np.int64
    )

    y_time = np.asarray(
        y_time_all,
        dtype=np.float32
    )

    y_time_class = np.asarray(
        y_time_class_all,
        dtype=np.int64
    )

    mask = np.asarray(
        mask_all,
        dtype=np.float32
    )

    subject_ids = np.asarray(
        subject_all
    )

    hadm_ids = np.asarray(
        hadm_all
    )

    # ========================================================
    # SHAPE CHECK
    # ========================================================

    if X.ndim != 3:

        raise ValueError(
            f"X doit être 3D : {X.shape}"
        )

    if X.shape[1] != SEQUENCE_LENGTH:

        raise ValueError(
            f"Sequence length incorrect : "
            f"{X.shape[1]}"
        )

    if X.shape[2] != EXPECTED_FEATURE_COLUMNS:

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{X.shape[2]}"
        )

    if y_event.shape[0] != X.shape[0]:

        raise ValueError(
            "y_event et X ont des tailles différentes."
        )

    if y_time.shape[0] != X.shape[0]:

        raise ValueError(
            "y_time et X ont des tailles différentes."
        )

    if y_time_class.shape[0] != X.shape[0]:

        raise ValueError(
            "y_time_class et X ont des tailles différentes."
        )

    if mask.shape != (
        X.shape[0],
        SEQUENCE_LENGTH
    ):

        raise ValueError(
            f"Mask incorrect : {mask.shape}"
        )

    # ========================================================
    # FINITE CHECK
    # ========================================================

    if not np.isfinite(X).all():

        raise ValueError(
            "X contient NaN ou Inf."
        )

    if not np.isfinite(y_time).all():

        raise ValueError(
            "y_time contient NaN ou Inf."
        )

    # ========================================================
    # EVENT CHECK
    # ========================================================

    unique_events = sorted(
        np.unique(
            y_event
        ).tolist()
    )

    # ========================================================
    # TIME CLASS CHECK
    # ========================================================

    unique_time_classes = sorted(
        np.unique(
            y_time_class
        ).tolist()
    )

    invalid_time_classes = [
        c
        for c in unique_time_classes
        if c not in TIME_INTERVAL_LABELS
    ]

    if invalid_time_classes:

        raise ValueError(
            f"Classes temporelles invalides : "
            f"{invalid_time_classes}"
        )

    # ========================================================
    # PRINT
    # ========================================================

    print(
        f"\nNombre de séquences : {X.shape[0]}"
    )

    print(
        f"X             : {X.shape}"
    )

    print(
        f"y_event       : {y_event.shape}"
    )

    print(
        f"y_time        : {y_time.shape}"
    )

    print(
        f"y_time_class  : {y_time_class.shape}"
    )

    print(
        f"mask          : {mask.shape}"
    )

    print(
        f"subject_ids   : {subject_ids.shape}"
    )

    print(
        f"hadm_ids      : {hadm_ids.shape}"
    )

    print(
        "\nÉvénements présents :"
    )

    print(
        unique_events
    )

    print(
        f"Nombre de classes événement : "
        f"{len(unique_events)}"
    )

    print(
        "\nClasses temps présentes :"
    )

    print(
        unique_time_classes
    )

    print(
        "\nTime intervals :"
    )

    for class_id in unique_time_classes:

        count = int(
            np.sum(
                y_time_class == class_id
            )
        )

        print(
            f"  {class_id} : "
            f"{TIME_INTERVAL_LABELS[class_id]:<8} "
            f"({count})"
        )

    print(
        "\nDélai réel y_time :"
    )

    print(
        f"Min    : {y_time.min():.2f} sec"
    )

    print(
        f"Max    : {y_time.max():.2f} sec"
    )

    print(
        f"Moyenne: {y_time.mean():.2f} sec"
    )

    return (
        X,
        y_event,
        y_time,
        y_time_class,
        mask,
        subject_ids,
        hadm_ids
    )


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(
    input_path,
    dataset_name,
    remove_technical=True
):

    print("\n" + "#" * 70)
    print(f"LOADING {dataset_name}")
    print("#" * 70)

    print(
        f"Path : {input_path}"
    )

    if not input_path.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {input_path}"
        )

    dataframe = pd.read_csv(
        input_path
    )

    print(
        f"Shape originale : {dataframe.shape}"
    )

    if remove_technical:

        dataframe = remove_technical_columns(
            dataframe,
            dataset_name
        )

    dataframe = check_dataset(
        dataframe,
        dataset_name
    )

    dataframe = sort_dataset(
        dataframe,
        dataset_name
    )

    return dataframe


# ============================================================
# SAVE SEQUENCES
# ============================================================

def save_sequences(
    result,
    dataset_name
):

    (
        X,
        y_event,
        y_time,
        y_time_class,
        mask,
        subject_ids,
        hadm_ids
    ) = result

    name = dataset_name.lower()

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    X_PATH = (
        X_DIR
        / f"X_{name}.npy"
    )

    Y_EVENT_PATH = (
        Y_EVENT_DIR
        / f"y_event_{name}.npy"
    )

    Y_TIME_PATH = (
        Y_TIME_DIR
        / f"y_time_{name}.npy"
    )

    Y_TIME_CLASS_PATH = (
        Y_TIME_CLASS_DIR
        / f"y_time_class_{name}.npy"
    )

    MASK_PATH = (
        MASK_DIR
        / f"mask_{name}.npy"
    )

    SUBJECT_PATH = (
        SUBJECT_DIR
        / f"subject_ids_{name}.npy"
    )

    HADM_PATH = (
        HADM_DIR
        / f"hadm_ids_{name}.npy"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    np.save(
        X_PATH,
        X
    )

    np.save(
        Y_EVENT_PATH,
        y_event
    )

    np.save(
        Y_TIME_PATH,
        y_time
    )

    np.save(
        Y_TIME_CLASS_PATH,
        y_time_class
    )

    np.save(
        MASK_PATH,
        mask
    )

    np.save(
        SUBJECT_PATH,
        subject_ids
    )

    np.save(
        HADM_PATH,
        hadm_ids
    )

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print(f"SAVED {dataset_name}")
    print("=" * 70)

    print(
        f"✓ X            : {X_PATH}"
    )

    print(
        f"✓ y_event      : {Y_EVENT_PATH}"
    )

    print(
        f"✓ y_time       : {Y_TIME_PATH}"
    )

    print(
        f"✓ y_time_class : {Y_TIME_CLASS_PATH}"
    )

    print(
        f"✓ mask         : {MASK_PATH}"
    )

    print(
        f"✓ subject      : {SUBJECT_PATH}"
    )

    print(
        f"✓ hadm         : {HADM_PATH}"
    )


# ============================================================
# PROCESS DATASET
# ============================================================

def process_dataset(
    input_path,
    dataset_name,
    remove_technical=True
):

    dataframe = load_dataset(
        input_path=input_path,
        dataset_name=dataset_name,
        remove_technical=remove_technical
    )

    result = build_sequences(
        dataframe=dataframe,
        dataset_name=dataset_name
    )

    save_sequences(
        result=result,
        dataset_name=dataset_name
    )

    return result


# ============================================================
# SUMMARY
# ============================================================

def print_result_summary(
    result,
    dataset_name
):

    (
        X,
        y_event,
        y_time,
        y_time_class,
        mask,
        subject_ids,
        hadm_ids
    ) = result

    print("\n" + "-" * 70)
    print(dataset_name)
    print("-" * 70)

    print(
        f"X            : {X.shape}"
    )

    print(
        f"y_event      : {y_event.shape}"
    )

    print(
        f"y_time       : {y_time.shape}"
    )

    print(
        f"y_time_class : {y_time_class.shape}"
    )

    print(
        f"mask         : {mask.shape}"
    )

    print(
        f"subject      : {subject_ids.shape}"
    )

    print(
        f"hadm         : {hadm_ids.shape}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "#" * 70)
    print("SEQUENCE BUILDER")
    print("#" * 70)

    print(
        "\nOBJECTIF :"
    )

    print(
        "Prédire le prochain événement clinique "
        "et son intervalle temporel."
    )

    print(
        "\nCONFIGURATION :"
    )

    print(
        f"Sequence length : {SEQUENCE_LENGTH}"
    )

    print(
        f"Input features  : {EXPECTED_FEATURE_COLUMNS}"
    )

    print(
        f"Total columns   : {EXPECTED_TOTAL_COLUMNS}"
    )

    print(
        "Event classes   : déterminées depuis les données"
    )

    print(
        "Time classes    : 7 intervalles"
    )

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    check_configuration()

    # --------------------------------------------------------
    # Directories
    # --------------------------------------------------------

    create_output_directories()

    # ========================================================
    # TRAIN
    # ========================================================

    train_result = process_dataset(
        input_path=TRAIN_PATH,
        dataset_name="TRAIN",
        remove_technical=True
    )

    print_result_summary(
        train_result,
        "TRAIN"
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    validation_result = process_dataset(
        input_path=VALIDATION_PATH,
        dataset_name="VALIDATION",
        remove_technical=True
    )

    print_result_summary(
        validation_result,
        "VALIDATION"
    )

    # ========================================================
    # TEST
    # ========================================================

    test_result = process_dataset(
        input_path=TEST_PATH,
        dataset_name="TEST",
        remove_technical=True
    )

    print_result_summary(
        test_result,
        "TEST"
    )

    # ========================================================
    # FINAL
    # ========================================================

    print("\n" + "#" * 70)
    print("SEQUENCE BUILDER TERMINÉ")
    print("#" * 70)

    print(
        "\n✓ 68 features"
    )

    print(
        "✓ Sequence length = 5"
    )

    print(
        "✓ Padding à gauche"
    )

    print(
        "✓ Mask sauvegardé"
    )

    print(
        "✓ y_event = prochain événement"
    )

    print(
        "✓ y_time = délai réel en secondes"
    )

    print(
        "✓ y_time_class = intervalle temporel"
    )

    print(
        "✓ Aucun scaling"
    )

    print(
        "✓ Aucun encoding"
    )

    print(
        "✓ Aucun fit"
    )

    print(
        "✓ Aucun nombre maximal d'événements"
    )

    print(
        "✓ Train / Validation / Test séparés"
    )

    print(
        "\n✓ Fichiers prêts pour le GRU."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
