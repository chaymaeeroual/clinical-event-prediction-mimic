from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

MODEL_READY_DIR = DATA_DIR / "model_ready"

XY_DIR = MODEL_READY_DIR / "x_y"


# ------------------------------------------------------------
# TRAIN
# ------------------------------------------------------------

X_TRAIN_PATH = XY_DIR / "X_train.npy"
Y_TRAIN_PATH = XY_DIR / "y_event_train.npy"


# ------------------------------------------------------------
# VALIDATION
# ------------------------------------------------------------

X_VALIDATION_PATH = XY_DIR / "X_validation.npy"
Y_VALIDATION_PATH = XY_DIR / "y_event_validation.npy"


# ------------------------------------------------------------
# TEST
# ------------------------------------------------------------
# IMPORTANT :
# Le TEST n'est volontairement PAS chargé.
# ------------------------------------------------------------


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

MODEL_NAME = "catboost_next_event"

PREDICTIONS_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "predictions"
    / "catboost_next_event"
)

METRICS_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "metrics"
    / "catboost_next_event"
)

FEATURES_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "features"
    / "catboost_next_event"
)

MODEL_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "models"
    / "catboost_next_event"
)


VALIDATION_PREDICTIONS_DIR = PREDICTIONS_DIR / "validation"

VALIDATION_METRICS_DIR = METRICS_DIR / "validation"

VALIDATION_CONFUSION_DIR = METRICS_DIR / "validation"

CLASS_WEIGHTS_DIR = METRICS_DIR / "class_weights"


for directory in [
    VALIDATION_PREDICTIONS_DIR,
    VALIDATION_METRICS_DIR,
    VALIDATION_CONFUSION_DIR,
    FEATURES_DIR,
    MODEL_DIR,
    CLASS_WEIGHTS_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


# ============================================================
# CONSTANTS
# ============================================================

N_FEATURES = 66

N_CLASSES = 6

RANDOM_STATE = 42


# ============================================================
# FEATURE NAMES
# ============================================================

FEATURE_NAMES = [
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
    "has_previous_event",
    "previous_clinical_event",
    "time_since_previous_event",
]


# ============================================================
# CHECK FEATURE NAMES
# ============================================================

def check_feature_names():

    print()
    print("=" * 70)
    print("FEATURE CONFIGURATION")
    print("=" * 70)

    print(f"Nombre de features : {len(FEATURE_NAMES)}")

    if len(FEATURE_NAMES) != N_FEATURES:
        raise ValueError(
            f"ERREUR : {len(FEATURE_NAMES)} features "
            f"au lieu de {N_FEATURES}."
        )

    for i, name in enumerate(FEATURE_NAMES):
        print(f"{i:03d} : {name}")

    print()
    print("✓ Les 66 features sont correctement définies.")


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print()
    print("=" * 70)
    print("CHARGEMENT DES DONNÉES")
    print("=" * 70)

    print()
    print("Chargement X_train")
    print(f"Path : {X_TRAIN_PATH}")

    X_train = np.load(X_TRAIN_PATH)

    print(f"Shape : {X_train.shape}")
    print(f"Dtype : {X_train.dtype}")

    print()
    print("Chargement y_event_train")
    print(f"Path : {Y_TRAIN_PATH}")

    y_train = np.load(Y_TRAIN_PATH)

    print(f"Shape : {y_train.shape}")
    print(f"Dtype : {y_train.dtype}")

    print()
    print("Chargement X_validation")
    print(f"Path : {X_VALIDATION_PATH}")

    X_validation = np.load(X_VALIDATION_PATH)

    print(f"Shape : {X_validation.shape}")
    print(f"Dtype : {X_validation.dtype}")

    print()
    print("Chargement y_event_validation")
    print(f"Path : {Y_VALIDATION_PATH}")

    y_validation = np.load(Y_VALIDATION_PATH)

    print(f"Shape : {y_validation.shape}")
    print(f"Dtype : {y_validation.dtype}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
    )


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_dataset(
    X,
    y,
    dataset_name
):

    print()
    print(f"--- {dataset_name} ---")

    print(f"X shape : {X.shape}")
    print(f"y shape : {y.shape}")

    # --------------------------------------------------------
    # X dimensions
    # --------------------------------------------------------

    if X.ndim != 2:

        raise ValueError(
            f"{dataset_name}: X doit être 2D."
        )

    # --------------------------------------------------------
    # Feature count
    # --------------------------------------------------------

    if X.shape[1] != N_FEATURES:

        raise ValueError(
            f"{dataset_name}: X possède "
            f"{X.shape[1]} features au lieu de {N_FEATURES}."
        )

    # --------------------------------------------------------
    # y dimensions
    # --------------------------------------------------------

    if y.ndim != 1:

        raise ValueError(
            f"{dataset_name}: y doit être 1D."
        )

    # --------------------------------------------------------
    # Same number of samples
    # --------------------------------------------------------

    if X.shape[0] != y.shape[0]:

        raise ValueError(
            f"{dataset_name}: nombre d'échantillons différent."
        )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    if np.isnan(X).any():

        raise ValueError(
            f"{dataset_name}: X contient des NaN."
        )

    if np.isnan(y).any():

        raise ValueError(
            f"{dataset_name}: y contient des NaN."
        )

    # --------------------------------------------------------
    # Infinite
    # --------------------------------------------------------

    if np.isinf(X).any():

        raise ValueError(
            f"{dataset_name}: X contient des valeurs infinies."
        )

    # --------------------------------------------------------
    # Target classes
    # --------------------------------------------------------

    unique_classes = np.unique(y)

    invalid_classes = [
        c for c in unique_classes
        if c < 0 or c >= N_CLASSES
    ]

    if invalid_classes:

        raise ValueError(
            f"{dataset_name}: classes invalides : "
            f"{invalid_classes}"
        )

    print("✓ X valide")
    print("✓ y valide")


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

def print_class_distribution(
    y,
    dataset_name
):

    print()
    print("=" * 70)
    print(dataset_name)
    print("=" * 70)

    counts = np.bincount(
        y.astype(int),
        minlength=N_CLASSES
    )

    total = len(y)

    for event_class in range(N_CLASSES):

        count = counts[event_class]

        percentage = (
            count / total * 100
            if total > 0
            else 0
        )

        print(
            f"Event {event_class}: "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


# ============================================================
# CLASS WEIGHTS
# ============================================================

def calculate_class_weights(y):

    print()
    print("=" * 70)
    print("CALCUL DES POIDS DE CLASSES")
    print("=" * 70)

    counts = np.bincount(
        y.astype(int),
        minlength=N_CLASSES
    )

    total = len(y)

    weights = {}

    for event_class in range(N_CLASSES):

        count = counts[event_class]

        if count == 0:

            weight = 0.0

        else:

            weight = (
                total
                / (N_CLASSES * count)
            )

        weights[event_class] = float(weight)

        print(
            f"Event {event_class} : "
            f"count={count} "
            f"weight={weight:.6f}"
        )

    return weights


# ============================================================
# SAVE CLASS WEIGHTS
# ============================================================

def save_class_weights(weights):

    output_path = (
        CLASS_WEIGHTS_DIR
        / "class_weights_train.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            weights,
            f,
            indent=4
        )

    print()
    print(
        f"✓ Poids sauvegardés : {output_path}"
    )


# ============================================================
# CREATE CATBOOST CLASS WEIGHTS
# ============================================================

def create_class_weights_array(
    weights
):

    return [
        weights[i]
        for i in range(N_CLASSES)
    ]


# ============================================================
# CREATE MODEL
# ============================================================

def create_model(
    class_weights
):

    print()
    print("=" * 70)
    print("CRÉATION DU MODÈLE CATBOOST")
    print("=" * 70)

    model = CatBoostClassifier(

        # ----------------------------------------------------
        # Classification multiclasses
        # ----------------------------------------------------

        loss_function="MultiClass",

        eval_metric="MultiClass",

        classes_count=N_CLASSES,

        # ----------------------------------------------------
        # Trees
        # ----------------------------------------------------

        iterations=1000,

        depth=6,

        learning_rate=0.03,

        # ----------------------------------------------------
        # Regularization
        # ----------------------------------------------------

        l2_leaf_reg=3.0,

        random_strength=1.0,

        # ----------------------------------------------------
        # Sampling
        # ----------------------------------------------------

        bootstrap_type="Bernoulli",

        subsample=0.8,

        # ----------------------------------------------------
        # Class imbalance
        # ----------------------------------------------------

        class_weights=class_weights,

        # ----------------------------------------------------
        # Random
        # ----------------------------------------------------

        random_seed=RANDOM_STATE,

        # ----------------------------------------------------
        # CPU
        # ----------------------------------------------------

        thread_count=-1,

        # ----------------------------------------------------
        # Verbose
        # ----------------------------------------------------

        verbose=100,

        # ----------------------------------------------------
        # Reproducibility
        # ----------------------------------------------------

        allow_writing_files=False,
    )

    print()
    print("Paramètres :")
    print(f"loss_function     : MultiClass")
    print(f"classes_count     : {N_CLASSES}")
    print(f"iterations        : 1000")
    print(f"depth             : 6")
    print(f"learning_rate     : 0.03")
    print(f"l2_leaf_reg       : 3.0")
    print(f"random_strength   : 1.0")
    print(f"subsample         : 0.8")
    print(f"random_seed       : {RANDOM_STATE}")
    print(f"thread_count      : -1")
    print(f"class_weights     : TRAIN uniquement")

    print()
    print("✓ Modèle CatBoost créé.")

    return model


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    print()
    print("=" * 70)
    print("ENTRAÎNEMENT CATBOOST")
    print("=" * 70)

    print()
    print(f"TRAIN      : {X_train.shape}")
    print(f"VALIDATION : {X_validation.shape}")

    print()
    print("Early stopping : 50 rounds")

    print()
    print("Entraînement sur TRAIN uniquement...")

    model.fit(

        X_train,

        y_train,

        eval_set=(
            X_validation,
            y_validation
        ),

        use_best_model=True,

        early_stopping_rounds=50,

        verbose=100,
    )

    print()
    print("✓ Entraînement terminé.")

    try:

        best_iteration = (
            model.get_best_iteration()
        )

        print(
            f"Best iteration : {best_iteration}"
        )

    except Exception:

        best_iteration = None

    return model, best_iteration


# ============================================================
# PREDICTIONS
# ============================================================

def predict_model(
    model,
    X,
    dataset_name
):

    print()
    print("=" * 70)
    print(f"PRÉDICTIONS - {dataset_name}")
    print("=" * 70)

    probabilities = model.predict_proba(X)

    probabilities = np.asarray(
        probabilities
    )

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    predictions = predictions.astype(
        np.int64
    )

    print(
        f"Nombre de prédictions : "
        f"{len(predictions)}"
    )

    print(
        f"Shape probabilities : "
        f"{probabilities.shape}"
    )

    return (
        predictions,
        probabilities
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    y_true,
    y_pred,
    dataset_name
):

    print()
    print("=" * 70)
    print(f"MÉTRIQUES {dataset_name}")
    print("=" * 70)

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            y_pred
        )
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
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

    print()
    print(
        f"Accuracy           : "
        f"{accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy  : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"Macro Precision    : "
        f"{macro_precision:.4f}"
    )

    print(
        f"Macro Recall       : "
        f"{macro_recall:.4f}"
    )

    print(
        f"Macro F1           : "
        f"{macro_f1:.4f}"
    )

    print(
        f"Weighted F1        : "
        f"{weighted_f1:.4f}"
    )

    print()
    print("Classification report :")

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(N_CLASSES)),
        zero_division=0
    )

    print(report)

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "macro_precision": float(
            macro_precision
        ),
        "macro_recall": float(
            macro_recall
        ),
        "macro_f1": float(
            macro_f1
        ),
        "weighted_f1": float(
            weighted_f1
        ),
        "classification_report": (
            classification_report(
                y_true,
                y_pred,
                labels=list(range(N_CLASSES)),
                output_dict=True,
                zero_division=0
            )
        )
    }


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(N_CLASSES))
    )

    columns = [
        f"pred_event_{i}"
        for i in range(N_CLASSES)
    ]

    index = [
        f"true_event_{i}"
        for i in range(N_CLASSES)
    ]

    cm_df = pd.DataFrame(
        cm,
        columns=columns,
        index=index
    )

    print()
    print("Confusion matrix :")

    print(cm_df)

    output_path = (
        VALIDATION_CONFUSION_DIR
        / "validation_confusion_matrix.csv"
    )

    cm_df.to_csv(
        output_path,
        index=True
    )

    print()
    print(
        f"✓ Matrice sauvegardée : "
        f"{output_path}"
    )

    return cm_df


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_true,
    y_pred,
    probabilities
):

    data = {

        "true_event": y_true,

        "predicted_event": y_pred,

    }

    for event_class in range(N_CLASSES):

        data[
            f"prob_event_{event_class}"
        ] = probabilities[:, event_class]

    predictions_df = pd.DataFrame(
        data
    )

    output_path = (
        VALIDATION_PREDICTIONS_DIR
        / "validation_predictions.csv"
    )

    predictions_df.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        f"✓ Prédictions sauvegardées : "
        f"{output_path}"
    )

    print(
        f"Shape : {predictions_df.shape}"
    )

    return predictions_df


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(
    metrics
):

    output_path = (
        VALIDATION_METRICS_DIR
        / "validation_metrics.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    print()
    print(
        f"✓ Métriques sauvegardées : "
        f"{output_path}"
    )


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

def save_feature_importance(
    model
):

    importance = model.get_feature_importance()

    importance_df = pd.DataFrame({

        "feature": FEATURE_NAMES,

        "importance": importance

    })

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    print(
        importance_df.to_string(
            index=False
        )
    )

    output_path = (
        FEATURES_DIR
        / "feature_importance.csv"
    )

    importance_df.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        f"✓ Feature importance sauvegardée : "
        f"{output_path}"
    )

    return importance_df


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(
    model
):

    # --------------------------------------------------------
    # Native CatBoost model
    # --------------------------------------------------------

    native_model_path = (
        MODEL_DIR
        / "next_event.cbm"
    )

    model.save_model(
        native_model_path
    )

    print()
    print(
        f"✓ Modèle CatBoost sauvegardé : "
        f"{native_model_path}"
    )

    # --------------------------------------------------------
    # Joblib
    # --------------------------------------------------------

    joblib_path = (
        MODEL_DIR
        / "next_event.joblib"
    )

    joblib.dump(
        model,
        joblib_path
    )

    print()
    print(
        f"✓ Modèle joblib sauvegardé : "
        f"{joblib_path}"
    )

    return (
        native_model_path,
        joblib_path
    )


# ============================================================
# SAVE PARAMETERS
# ============================================================

def save_parameters(
    best_iteration
):

    parameters = {

        "model": "CatBoostClassifier",

        "objective": "MultiClass",

        "num_class": N_CLASSES,

        "n_features": N_FEATURES,

        "iterations": 1000,

        "depth": 6,

        "learning_rate": 0.03,

        "l2_leaf_reg": 3.0,

        "random_strength": 1.0,

        "bootstrap_type": "Bernoulli",

        "subsample": 0.8,

        "random_state": RANDOM_STATE,

        "thread_count": -1,

        "class_weight_source": "TRAIN_ONLY",

        "early_stopping_rounds": 50,

        "best_iteration": (
            int(best_iteration)
            if best_iteration is not None
            else None
        ),

        "augmentation": False,

        "smote": False,

        "scaling": False,

        "sequences": False,

        "test_used": False,

        "training_dataset": "TRAIN",

        "validation_dataset": "VALIDATION",

        "test_dataset": "NOT_USED"

    }

    output_path = (
        MODEL_DIR
        / "parameters.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            parameters,
            f,
            indent=4
        )

    print()
    print(
        f"✓ Paramètres sauvegardés : "
        f"{output_path}"
    )


# ============================================================
# SAVE FEATURE NAMES
# ============================================================

def save_feature_names():

    output_path = (
        MODEL_DIR
        / "feature_names.txt"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        for i, feature in enumerate(
            FEATURE_NAMES
        ):

            f.write(
                f"{i:03d} : {feature}\n"
            )

    print()
    print(
        f"✓ Feature names sauvegardés : "
        f"{output_path}"
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

def print_final_summary(
    X_train,
    y_train,
    X_validation,
    y_validation,
    metrics,
    best_iteration
):

    print()
    print()
    print("=" * 70)
    print("RÉSUMÉ FINAL")
    print("=" * 70)

    print()

    print("TRAIN")
    print(
        f"X : {X_train.shape}"
    )
    print(
        f"y : {y_train.shape}"
    )

    print()

    print("VALIDATION")
    print(
        f"X : {X_validation.shape}"
    )
    print(
        f"y : {y_validation.shape}"
    )

    print()

    print(
        f"Accuracy          : "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1       : "
        f"{metrics['weighted_f1']:.4f}"
    )

    print()

    print(
        f"Best iteration : "
        f"{best_iteration}"
    )

    print()

    print("TEST")
    print("NON UTILISÉ À CETTE ÉTAPE")

    print()

    print("=" * 70)
    print("RÈGLES RESPECTÉES")
    print("=" * 70)

    print()

    print("✓ Aucune augmentation")
    print("✓ Aucun SMOTE")
    print("✓ Aucun scaling")
    print("✓ Pas de séquences")
    print("✓ TRAIN uniquement pour l'entraînement")
    print("✓ VALIDATION uniquement pour évaluation/sélection")
    print("✓ TEST NON UTILISÉ")

    print()

    print("=" * 70)
    print("FICHIERS PRINCIPAUX")
    print("=" * 70)

    print()

    print(
        "MODÈLE :"
    )

    print(
        MODEL_DIR
        / "next_event.joblib"
    )

    print()

    print(
        "PRÉDICTIONS VALIDATION :"
    )

    print(
        VALIDATION_PREDICTIONS_DIR
        / "validation_predictions.csv"
    )

    print()

    print(
        "MÉTRIQUES VALIDATION :"
    )

    print(
        VALIDATION_METRICS_DIR
        / "validation_metrics.json"
    )

    print()

    print(
        "CONFUSION MATRIX :"
    )

    print(
        VALIDATION_CONFUSION_DIR
        / "validation_confusion_matrix.csv"
    )

    print()

    print(
        "FEATURE IMPORTANCE :"
    )

    print(
        FEATURES_DIR
        / "feature_importance.csv"
    )

    print()

    print("=" * 70)


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("CATBOOST - NEXT CLINICAL EVENT")
    print("=" * 70)

    print()
    print("OBJECTIF")
    print("Prédire le prochain événement clinique.")

    print()
    print("TARGET")
    print("y_event = next_clinical_event")

    print()
    print("RÈGLES")
    print("✓ Aucune augmentation")
    print("✓ Aucun SMOTE")
    print("✓ Aucun scaling")
    print("✓ Pas de séquences")
    print("✓ TRAIN uniquement pour l'entraînement")
    print("✓ VALIDATION uniquement pour évaluation / sélection")
    print("✓ TEST NON UTILISÉ")

    # --------------------------------------------------------
    # Feature configuration
    # --------------------------------------------------------

    check_feature_names()

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_data()

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    validate_dataset(
        X_train,
        y_train,
        "TRAIN"
    )

    validate_dataset(
        X_validation,
        y_validation,
        "VALIDATION"
    )

    print()
    print(
        "✓ Tous les datasets sont valides."
    )

    # --------------------------------------------------------
    # Class distributions
    # --------------------------------------------------------

    print_class_distribution(
        y_train,
        "DISTRIBUTION TRAIN"
    )

    print_class_distribution(
        y_validation,
        "DISTRIBUTION VALIDATION"
    )

    # --------------------------------------------------------
    # Class weights
    # --------------------------------------------------------

    class_weights_dict = (
        calculate_class_weights(
            y_train
        )
    )

    save_class_weights(
        class_weights_dict
    )

    class_weights = (
        create_class_weights_array(
            class_weights_dict
        )
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = create_model(
        class_weights
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    (
        model,
        best_iteration
    ) = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # Validation predictions
    # --------------------------------------------------------

    (
        validation_predictions,
        validation_probabilities
    ) = predict_model(
        model,
        X_validation,
        "VALIDATION"
    )

    # --------------------------------------------------------
    # Validation evaluation
    # --------------------------------------------------------

    validation_metrics = evaluate_model(
        y_validation,
        validation_predictions,
        "VALIDATION"
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    save_confusion_matrix(
        y_validation,
        validation_predictions
    )

    # --------------------------------------------------------
    # Predictions CSV
    # --------------------------------------------------------

    save_predictions(
        y_validation,
        validation_predictions,
        validation_probabilities
    )

    # --------------------------------------------------------
    # Metrics JSON
    # --------------------------------------------------------

    save_metrics(
        validation_metrics
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    save_feature_importance(
        model
    )

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    save_model(
        model
    )

    # --------------------------------------------------------
    # Save parameters
    # --------------------------------------------------------

    save_parameters(
        best_iteration
    )

    # --------------------------------------------------------
    # Save feature names
    # --------------------------------------------------------

    save_feature_names()

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print_final_summary(
        X_train,
        y_train,
        X_validation,
        y_validation,
        validation_metrics,
        best_iteration
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()