# ============================================================
# XGBOOST SAFE CLINICAL TRAJECTORY MODEL
# ============================================================
#
# OBJECTIF :
#   1. Prédire le prochain événement clinique
#   2. Prédire l'intervalle temporel jusqu'à cet événement
#
# IMPORTANT :
#
#   - Le modèle ne voit JAMAIS la ligne cible.
#   - clinical_event de l'historique est autorisé :
#       c'est l'événement déjà observé.
#   - clinical_event_time absolu N'EST PAS utilisé comme feature.
#   - On utilise uniquement les informations disponibles
#     AVANT l'événement cible.
#
#   EVENT :
#       XGBoost classification équilibrée
#
#   TIME :
#       XGBoost classification équilibrée
#       sur 7 intervalles temporels
#
#   Pas de scaling.
#   Pas de scaler.pkl.
#   Pas de régression du temps exact.
#
# ============================================================

from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

SEQUENCE_LENGTH = 5

N_EVENT_CLASSES = 6
N_TIME_CLASSES = 7


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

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
# OUTPUT
# ============================================================

ARTIFACT_DIR = (
    BASE_DIR
    / "artifacts"
    / "xgboost_safe"
)

MODEL_DIR = ARTIFACT_DIR / "models"

RESULT_DIR = ARTIFACT_DIR / "results"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# COLUMN CONFIGURATION
# ============================================================

ID_COLUMNS = [
    "subject_id",
    "hadm_id",
]

EVENT_COLUMN = "clinical_event"

TIME_COLUMN = "clinical_event_time"

ORDER_COLUMN = "event_order"


# ============================================================
# ORIGINAL 68 FEATURES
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

    "clinical_event",
    "clinical_event_time",
    "event_order",
]


# ============================================================
# SAFE FEATURES
# ============================================================
#
# On enlève :
#
#   clinical_event_time
#
# car c'est un temps absolu.
#
# On garde :
#
#   clinical_event
#
# car dans X il représente uniquement un événement
# DÉJÀ OBSERVÉ dans l'historique.
#
# On enlève aussi event_order pour éviter de donner
# directement une information de position.
#
# ============================================================

SAFE_FEATURE_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column not in [
        TIME_COLUMN,
        ORDER_COLUMN,
    ]
]


# ============================================================
# TIME INTERVALS
# ============================================================

TIME_INTERVAL_LABELS = {
    0: "<1h",
    1: "1h-6h",
    2: "6h-24h",
    3: "1j-3j",
    4: "3j-7j",
    5: "7j-30j",
    6: ">30j",
}


# ============================================================
# TIME CLASSIFICATION
# ============================================================

def time_to_class(seconds):

    if not np.isfinite(seconds):

        raise ValueError(
            f"Temps invalide : {seconds}"
        )

    if seconds < 0:

        raise ValueError(
            f"Temps négatif : {seconds}"
        )

    if seconds < 3600:
        return 0

    if seconds < 21600:
        return 1

    if seconds < 86400:
        return 2

    if seconds < 259200:
        return 3

    if seconds < 604800:
        return 4

    if seconds < 2592000:
        return 5

    return 6


# ============================================================
# SEED
# ============================================================

def set_seed():

    random.seed(SEED)

    np.random.seed(SEED)

    print(
        f"✓ Seed : {SEED}"
    )


# ============================================================
# LOAD CSV
# ============================================================

def load_dataframe(
    path,
    name
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"LOADING {name}"
    )

    print(
        "=" * 70
    )

    if not path.exists():

        raise FileNotFoundError(
            f"Fichier introuvable :\n{path}"
        )

    df = pd.read_csv(path)

    print(
        f"Shape : {df.shape}"
    )

    # --------------------------------------------------------
    # Remove technical columns if present
    # --------------------------------------------------------

    technical_columns = [
        "sequence_length",
        "sequence_id",
        "source",
        "timestep",
    ]

    removed = []

    for column in technical_columns:

        if column in df.columns:

            df = df.drop(
                columns=[column]
            )

            removed.append(column)

    if removed:

        print(
            f"✓ Colonnes techniques supprimées : "
            f"{removed}"
        )

    # --------------------------------------------------------
    # Required columns
    # --------------------------------------------------------

    required_columns = (
        ID_COLUMNS
        + FEATURE_COLUMNS
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{name} : colonnes manquantes :\n"
            f"{missing}"
        )

    # --------------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------------

    df[EVENT_COLUMN] = pd.to_numeric(
        df[EVENT_COLUMN],
        errors="coerce"
    )

    df[TIME_COLUMN] = pd.to_numeric(
        df[TIME_COLUMN],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    if df[EVENT_COLUMN].isna().any():

        raise ValueError(
            f"{name} : clinical_event contient NaN."
        )

    if df[TIME_COLUMN].isna().any():

        raise ValueError(
            f"{name} : clinical_event_time contient NaN."
        )

    if not np.isfinite(
        df[TIME_COLUMN].to_numpy(
            dtype=np.float64
        )
    ).all():

        raise ValueError(
            f"{name} : clinical_event_time contient "
            f"NaN ou Inf."
        )

    # --------------------------------------------------------
    # Event integer
    # --------------------------------------------------------

    event_values = df[
        EVENT_COLUMN
    ].to_numpy()

    if not np.allclose(
        event_values,
        np.round(event_values)
    ):

        raise ValueError(
            f"{name} : clinical_event doit être entier."
        )

    df[EVENT_COLUMN] = (
        df[EVENT_COLUMN]
        .astype(np.int64)
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    if ORDER_COLUMN not in df.columns:

        raise ValueError(
            f"{name} : event_order absent."
        )

    df = df.sort_values(
        by=[
            "hadm_id",
            TIME_COLUMN,
            ORDER_COLUMN,
        ],
        kind="mergesort"
    ).reset_index(
        drop=True
    )

    print(
        f"✓ Shape finale : {df.shape}"
    )

    print(
        f"✓ HADM : {df['hadm_id'].nunique()}"
    )

    return df


# ============================================================
# BUILD SAFE SEQUENCES
# ============================================================
#
# Exemple :
#
# E1 -> E2 -> E3 -> E4 -> E5 -> E6
#
# Pour prédire E6 :
#
# X = E1 E2 E3 E4 E5
# y = E6
#
# Pour prédire E5 :
#
# X = E1 E2 E3 E4
# y = E5
#
# Donc aucune ligne cible n'entre dans X.
#
# ============================================================

def build_sequences(
    df,
    dataset_name
):

    print(
        "\n"
        + "-" * 70
    )

    print(
        f"BUILD SAFE FEATURES - {dataset_name}"
    )

    print(
        "-" * 70
    )

    X_list = []

    y_event_list = []

    y_time_class_list = []

    y_time_seconds_list = []

    # --------------------------------------------------------
    # Group by patient admission
    # --------------------------------------------------------

    grouped = df.groupby(
        "hadm_id",
        sort=False
    )

    for hadm_id, group in grouped:

        group = group.reset_index(
            drop=True
        )

        n = len(group)

        if n < 2:

            continue

        # ----------------------------------------------------
        # Convert safe features
        # ----------------------------------------------------

        values = group[
            SAFE_FEATURE_COLUMNS
        ].copy()

        # ----------------------------------------------------
        # Numeric conversion
        # ----------------------------------------------------

        for column in SAFE_FEATURE_COLUMNS:

            values[column] = pd.to_numeric(
                values[column],
                errors="coerce"
            )

        # ----------------------------------------------------
        # Missing values
        #
        # We replace NaN with 0.
        # ----------------------------------------------------

        values = values.fillna(0.0)

        values_array = values.to_numpy(
            dtype=np.float32
        )

        events = group[
            EVENT_COLUMN
        ].to_numpy(
            dtype=np.int64
        )

        times = group[
            TIME_COLUMN
        ].to_numpy(
            dtype=np.float64
        )

        # ----------------------------------------------------
        # Build prediction examples
        # ----------------------------------------------------

        for target_index in range(
            1,
            n
        ):

            history_start = max(
                0,
                target_index - SEQUENCE_LENGTH
            )

            history = values_array[
                history_start:target_index
            ]

            history_length = len(history)

            # ------------------------------------------------
            # Padding
            # ------------------------------------------------

            sequence = np.zeros(
                (
                    SEQUENCE_LENGTH,
                    len(SAFE_FEATURE_COLUMNS)
                ),
                dtype=np.float32
            )

            mask = np.zeros(
                SEQUENCE_LENGTH,
                dtype=np.float32
            )

            padding = (
                SEQUENCE_LENGTH
                - history_length
            )

            sequence[
                padding:
            ] = history

            mask[
                padding:
            ] = 1.0

            # ------------------------------------------------
            # Target event
            # ------------------------------------------------

            target_event = int(
                events[target_index]
            )

            # ------------------------------------------------
            # Target time delta
            # ------------------------------------------------

            previous_time = (
                times[target_index - 1]
            )

            target_time = (
                times[target_index]
            )

            delta = (
                target_time
                - previous_time
            )

            if delta < 0:

                raise ValueError(
                    f"Delta négatif : "
                    f"hadm={hadm_id}"
                )

            time_class = time_to_class(
                delta
            )

            # ------------------------------------------------
            # Flatten
            # ------------------------------------------------

            flattened = sequence.reshape(
                -1
            )

            final_vector = np.concatenate(
                [
                    flattened,
                    mask,
                ]
            )

            X_list.append(
                final_vector
            )

            y_event_list.append(
                target_event
            )

            y_time_class_list.append(
                time_class
            )

            y_time_seconds_list.append(
                delta
            )

    # --------------------------------------------------------
    # Convert
    # --------------------------------------------------------

    if not X_list:

        raise ValueError(
            f"{dataset_name} : aucune séquence."
        )

    X = np.asarray(
        X_list,
        dtype=np.float32
    )

    y_event = np.asarray(
        y_event_list,
        dtype=np.int64
    )

    y_time_class = np.asarray(
        y_time_class_list,
        dtype=np.int64
    )

    y_time_seconds = np.asarray(
        y_time_seconds_list,
        dtype=np.float64
    )

    print(
        f"\nX : {X.shape}"
    )

    print(
        f"y_event : {y_event.shape}"
    )

    print(
        f"y_time_class : {y_time_class.shape}"
    )

    print(
        f"y_time_seconds : {y_time_seconds.shape}"
    )

    print(
        "\nEvent distribution :"
    )

    for c in sorted(
        np.unique(y_event)
    ):

        print(
            f"  Event {c} : "
            f"{np.sum(y_event == c)}"
        )

    print(
        "\nTime distribution :"
    )

    for c in range(
        N_TIME_CLASSES
    ):

        count = int(
            np.sum(
                y_time_class == c
            )
        )

        print(
            f"  {c} "
            f"({TIME_INTERVAL_LABELS[c]}) : "
            f"{count}"
        )

    print(
        "\nReal time :"
    )

    print(
        f"  Min    : {y_time_seconds.min():.2f} sec"
    )

    print(
        f"  Max    : {y_time_seconds.max():.2f} sec"
    )

    print(
        f"  Mean   : {y_time_seconds.mean():.2f} sec"
    )

    print(
        f"  Median : {np.median(y_time_seconds):.2f} sec"
    )

    return (
        X,
        y_event,
        y_time_class,
        y_time_seconds,
    )


# ============================================================
# EVENT MODEL
# ============================================================

def create_event_model():

    return XGBClassifier(

        objective="multi:softprob",

        num_class=N_EVENT_CLASSES,

        n_estimators=400,

        max_depth=5,

        learning_rate=0.03,

        subsample=0.85,

        colsample_bytree=0.85,

        min_child_weight=2,

        gamma=0.1,

        reg_alpha=0.1,

        reg_lambda=2.0,

        eval_metric="mlogloss",

        random_state=SEED,

        n_jobs=-1,
    )


# ============================================================
# TIME MODEL
# ============================================================

def create_time_model():

    return XGBClassifier(

        objective="multi:softprob",

        num_class=N_TIME_CLASSES,

        n_estimators=500,

        max_depth=5,

        learning_rate=0.03,

        subsample=0.85,

        colsample_bytree=0.85,

        min_child_weight=2,

        gamma=0.1,

        reg_alpha=0.1,

        reg_lambda=2.0,

        eval_metric="mlogloss",

        random_state=SEED,

        n_jobs=-1,
    )


# ============================================================
# SAFE CLASS WEIGHTS
# ============================================================
#
# Important :
#
# On calcule les poids uniquement sur TRAIN.
#
# Validation et TEST ne servent PAS à calculer les poids.
#
# ============================================================

def make_weights(
    y
):

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y
    )

    return weights.astype(
        np.float32
    )


# ============================================================
# EVENT EVALUATION
# ============================================================

def evaluate_event(
    y_true,
    y_pred,
    dataset_name
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"EVENT EVALUATION - {dataset_name}"
    )

    print(
        "=" * 70
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(
        f"Accuracy          : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : {balanced:.4f}"
    )

    print(
        f"Macro F1          : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1       : {weighted_f1:.4f}"
    )

    labels = list(
        range(N_EVENT_CLASSES)
    )

    print(
        "\nClassification Report :"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[
                f"Event {i}"
                for i in labels
            ],
            zero_division=0
        )
    )

    print(
        "Confusion Matrix :"
    )

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        )
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


# ============================================================
# TIME EVALUATION
# ============================================================

def evaluate_time(
    y_true,
    y_pred,
    dataset_name
):

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"TIME INTERVAL EVALUATION - {dataset_name}"
    )

    print(
        "=" * 70
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced = balanced_accuracy_score(
        y_true,
        y_pred
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )

    print(
        f"Accuracy          : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : {balanced:.4f}"
    )

    print(
        f"Macro F1          : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1       : {weighted_f1:.4f}"
    )

    labels = list(
        range(N_TIME_CLASSES)
    )

    print(
        "\nClassification Report :"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=[
                TIME_INTERVAL_LABELS[i]
                for i in labels
            ],
            zero_division=0
        )
    )

    print(
        "Confusion Matrix :"
    )

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=labels
        )
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


# ============================================================
# DATASET EVALUATION
# ============================================================

def evaluate_dataset(
    name,
    X,
    y_event,
    y_time_class,
    event_model,
    time_model,
):

    print(
        "\n"
        + "#" * 70
    )

    print(
        f"EVALUATION {name}"
    )

    print(
        "#" * 70
    )

    # --------------------------------------------------------
    # Event prediction
    # --------------------------------------------------------

    event_pred = event_model.predict(
        X
    ).astype(
        np.int64
    )

    # --------------------------------------------------------
    # Time prediction
    # --------------------------------------------------------

    time_pred = time_model.predict(
        X
    ).astype(
        np.int64
    )

    print(
        f"\n✓ Event predictions : "
        f"{len(event_pred)}"
    )

    print(
        f"✓ Time predictions  : "
        f"{len(time_pred)}"
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print(
        "\nEvent predictions distribution:"
    )

    for c in range(
        N_EVENT_CLASSES
    ):

        count = int(
            np.sum(
                event_pred == c
            )
        )

        print(
            f"  Event {c} : {count}"
        )

    print(
        "\nTime predictions distribution:"
    )

    for c in range(
        N_TIME_CLASSES
    ):

        count = int(
            np.sum(
                time_pred == c
            )
        )

        print(
            f"  {c} "
            f"({TIME_INTERVAL_LABELS[c]}) : "
            f"{count}"
        )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    event_results = evaluate_event(
        y_true=y_event,
        y_pred=event_pred,
        dataset_name=name
    )

    time_results = evaluate_time(
        y_true=y_time_class,
        y_pred=time_pred,
        dataset_name=name
    )

    # --------------------------------------------------------
    # Combined
    #
    # Macro F1 is used because accuracy is misleading
    # with imbalanced classes.
    # --------------------------------------------------------

    combined = (
        event_results["macro_f1"]
        +
        time_results["macro_f1"]
    ) / 2.0

    print(
        "\n"
        + "=" * 70
    )

    print(
        f"COMBINED SCORE - {name}"
    )

    print(
        "=" * 70
    )

    print(
        f"Event Macro F1 : "
        f"{event_results['macro_f1']:.4f}"
    )

    print(
        f"Time Macro F1  : "
        f"{time_results['macro_f1']:.4f}"
    )

    print(
        f"\nCombined Score : "
        f"{combined:.4f}"
    )

    return {
        "event": event_results,
        "time": time_results,
        "combined_score": float(combined),
        "event_predictions": event_pred,
        "time_predictions": time_pred,
    }


# ============================================================
# SAVE MODEL INFORMATION
# ============================================================

def save_json(
    data,
    path
):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n"
        + "#" * 70
    )

    print(
        "XGBOOST SAFE TRAINING + VALIDATION + TEST"
    )

    print(
        "#" * 70
    )

    print(
        "\nObjectif :"
    )

    print(
        "Prédire le prochain événement clinique "
        "et son intervalle temporel."
    )

    print(
        "\nIMPORTANT :"
    )

    print(
        "✓ La ligne cible n'entre jamais dans X."
    )

    print(
        "✓ clinical_event historique = autorisé."
    )

    print(
        "✓ clinical_event_time absolu = EXCLU."
    )

    print(
        "✓ event_order = EXCLU."
    )

    print(
        "✓ Pas de scaling."
    )

    print(
        "✓ Pas de scaler."
    )

    print(
        "✓ Time = classification par intervalle."
    )

    print(
        "\nNombre de features sûres par timestep : "
        f"{len(SAFE_FEATURE_COLUMNS)}"
    )

    print(
        "Sequence length : "
        f"{SEQUENCE_LENGTH}"
    )

    print(
        "Nombre de features finales : "
        f"{len(SAFE_FEATURE_COLUMNS) * SEQUENCE_LENGTH + SEQUENCE_LENGTH}"
    )

    # ========================================================
    # SEED
    # ========================================================

    set_seed()

    # ========================================================
    # LOAD
    # ========================================================

    train_df = load_dataframe(
        TRAIN_PATH,
        "TRAIN"
    )

    validation_df = load_dataframe(
        VALIDATION_PATH,
        "VALIDATION"
    )

    test_df = load_dataframe(
        TEST_PATH,
        "TEST"
    )

    # ========================================================
    # BUILD
    # ========================================================

    (
        X_train,
        y_event_train,
        y_time_train,
        y_time_seconds_train,
    ) = build_sequences(
        train_df,
        "TRAIN"
    )

    (
        X_val,
        y_event_val,
        y_time_val,
        y_time_seconds_val,
    ) = build_sequences(
        validation_df,
        "VALIDATION"
    )

    (
        X_test,
        y_event_test,
        y_time_test,
        y_time_seconds_test,
    ) = build_sequences(
        test_df,
        "TEST"
    )

    # ========================================================
    # CHECK EVENT CLASSES
    # ========================================================

    train_event_classes = np.unique(
        y_event_train
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TRAIN EVENT CLASSES"
    )

    print(
        "=" * 70
    )

    print(
        train_event_classes
    )

    if not np.array_equal(
        train_event_classes,
        np.arange(N_EVENT_CLASSES)
    ):

        raise ValueError(
            "\nLes classes EVENT du TRAIN doivent être "
            f"0..{N_EVENT_CLASSES - 1}.\n"
            f"Classes trouvées : {train_event_classes}"
        )

    # ========================================================
    # TIME CLASSES
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TIME CLASSES"
    )

    print(
        "=" * 70
    )

    print(
        "TRAIN :",
        np.unique(y_time_train)
    )

    print(
        "VALIDATION :",
        np.unique(y_time_val)
    )

    print(
        "TEST :",
        np.unique(y_time_test)
    )

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CLASS BALANCING"
    )

    print(
        "=" * 70
    )

    event_weights = make_weights(
        y_event_train
    )

    time_weights = make_weights(
        y_time_train
    )

    print(
        "✓ Event sample weights calculés sur TRAIN."
    )

    print(
        "✓ Time sample weights calculés sur TRAIN."
    )

    # ========================================================
    # EVENT MODEL
    # ========================================================

    print(
        "\n"
        + "#" * 70
    )

    print(
        "TRAIN EVENT MODEL"
    )

    print(
        "#" * 70
    )

    event_model = create_event_model()

    event_model.fit(
        X_train,
        y_event_train,
        sample_weight=event_weights,
        eval_set=[
            (
                X_val,
                y_event_val
            )
        ],
        verbose=False
    )

    print(
        "✓ Event model entraîné."
    )

    # ========================================================
    # TIME MODEL
    # ========================================================

    print(
        "\n"
        + "#" * 70
    )

    print(
        "TRAIN TIME INTERVAL MODEL"
    )

    print(
        "#" * 70
    )

    time_model = create_time_model()

    time_model.fit(
        X_train,
        y_time_train,
        sample_weight=time_weights,
        eval_set=[
            (
                X_val,
                y_time_val
            )
        ],
        verbose=False
    )

    print(
        "✓ Time interval model entraîné."
    )

    # ========================================================
    # SAVE MODELS
    # ========================================================

    event_model_path = (
        MODEL_DIR
        / "xgb_event_safe.json"
    )

    time_model_path = (
        MODEL_DIR
        / "xgb_time_interval_safe.json"
    )

    event_model.save_model(
        event_model_path
    )

    time_model.save_model(
        time_model_path
    )

    print(
        "\n✓ Event model :"
    )

    print(
        event_model_path
    )

    print(
        "\n✓ Time model :"
    )

    print(
        time_model_path
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    validation_results = evaluate_dataset(
        name="VALIDATION",
        X=X_val,
        y_event=y_event_val,
        y_time_class=y_time_val,
        event_model=event_model,
        time_model=time_model,
    )

    # ========================================================
    # TEST
    # ========================================================

    test_results = evaluate_dataset(
        name="TEST",
        X=X_test,
        y_event=y_event_test,
        y_time_class=y_time_test,
        event_model=event_model,
        time_model=time_model,
    )

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    prediction_path = (
        RESULT_DIR
        / "predictions.npz"
    )

    np.savez(
        prediction_path,

        y_event_test=y_event_test,

        y_event_pred=test_results[
            "event_predictions"
        ],

        y_time_test=y_time_test,

        y_time_pred=test_results[
            "time_predictions"
        ],

        y_time_seconds_test=y_time_seconds_test,
    )

    print(
        "\n✓ Predictions sauvegardées :"
    )

    print(
        prediction_path
    )

    # ========================================================
    # SAVE RESULTS JSON
    # ========================================================

    results = {

        "configuration": {

            "sequence_length":
                SEQUENCE_LENGTH,

            "safe_features_per_timestep":
                len(SAFE_FEATURE_COLUMNS),

            "final_input_features":
                len(SAFE_FEATURE_COLUMNS)
                * SEQUENCE_LENGTH
                + SEQUENCE_LENGTH,

            "event_classes":
                N_EVENT_CLASSES,

            "time_classes":
                N_TIME_CLASSES,

            "excluded_from_model": [
                TIME_COLUMN,
                ORDER_COLUMN,
            ],

            "event_history_allowed":
                True,

            "scaling":
                False,
        },

        "validation": {
            "event":
                validation_results["event"],

            "time":
                validation_results["time"],

            "combined_score":
                validation_results[
                    "combined_score"
                ],
        },

        "test": {
            "event":
                test_results["event"],

            "time":
                test_results["time"],

            "combined_score":
                test_results[
                    "combined_score"
                ],
        },
    }

    results_path = (
        RESULT_DIR
        / "results.json"
    )

    save_json(
        results,
        results_path
    )

    print(
        "\n✓ Results sauvegardés :"
    )

    print(
        results_path
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print(
        "\n"
        + "#" * 70
    )

    print(
        "FINAL TEST RESULTS"
    )

    print(
        "#" * 70
    )

    print(
        "\nEVENT"
    )

    print(
        f"Accuracy          : "
        f"{test_results['event']['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{test_results['event']['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{test_results['event']['macro_f1']:.4f}"
    )

    print(
        "\nTIME INTERVAL"
    )

    print(
        f"Accuracy          : "
        f"{test_results['time']['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{test_results['time']['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{test_results['time']['macro_f1']:.4f}"
    )

    print(
        "\nCOMBINED"
    )

    print(
        f"Score : "
        f"{test_results['combined_score']:.4f}"
    )

    print(
        "\n"
        + "#" * 70
    )

    print(
        "TERMINÉ"
    )

    print(
        "#" * 70
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()