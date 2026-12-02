

from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

MODEL_READY_DIR = DATA_DIR / "model_ready"

XY_DIR = MODEL_READY_DIR / "x_y"


# ============================================================
# DONNÉES TEST
# ============================================================

X_TEST_PATH = XY_DIR / "X_test.npy"
Y_TEST_PATH = XY_DIR / "y_event_test.npy"


# ============================================================
# MODÈLE LIGHTGBM
# ============================================================

MODEL_PATH = (
    MODEL_READY_DIR
    / "predictions"
    / "models"
    / "lightgbm_next_event"
    / "next_event.joblib"
)


# ============================================================
# SORTIES
# ============================================================

PREDICTIONS_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "predictions"
    / "lightgbm_next_event"
    / "test"
)

METRICS_DIR = (
    MODEL_READY_DIR
    / "predictions"
    / "metrics"
    / "lightgbm_next_event"
    / "test"
)


PREDICTIONS_PATH = (
    PREDICTIONS_DIR
    / "test_predictions.csv"
)

METRICS_PATH = (
    METRICS_DIR
    / "test_metrics.json"
)

CONFUSION_MATRIX_PATH = (
    METRICS_DIR
    / "test_confusion_matrix.csv"
)


# ============================================================
# FEATURES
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


N_FEATURES = 66

CLASS_LABELS = [0, 1, 2, 3, 4, 5]


# ============================================================
# 2. AFFICHAGE
# ============================================================

def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


# ============================================================
# 3. VÉRIFICATION FICHIER
# ============================================================

def check_file(path, description):
    if not path.exists():
        raise FileNotFoundError(
            f"\n"
            f"Fichier introuvable : {description}\n"
            f"Path : {path}\n"
            f"\n"
            f"Vérifie que le fichier existe."
        )

    print(f"✓ {description}")
    print(f"  Path : {path}")


# ============================================================
# 4. CHARGEMENT TEST
# ============================================================

def load_test_data():

    print_header("CHARGEMENT DES DONNÉES TEST")

    check_file(
        X_TEST_PATH,
        "X_test.npy"
    )

    check_file(
        Y_TEST_PATH,
        "y_event_test.npy"
    )

    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)

    print()
    print("X_test")
    print(f"Shape : {X_test.shape}")
    print(f"Dtype : {X_test.dtype}")

    print()
    print("y_test")
    print(f"Shape : {y_test.shape}")
    print(f"Dtype : {y_test.dtype}")

    return X_test, y_test


# ============================================================
# 5. VALIDATION DES DONNÉES
# ============================================================

def validate_test_data(X_test, y_test):

    print_header("VALIDATION DES DONNÉES TEST")

    # --------------------------------------------------------
    # X
    # --------------------------------------------------------

    if X_test.ndim != 2:
        raise ValueError(
            f"X_test doit être 2D.\n"
            f"Shape obtenue : {X_test.shape}"
        )

    if X_test.shape[1] != N_FEATURES:
        raise ValueError(
            f"Nombre de features incorrect.\n"
            f"Attendu : {N_FEATURES}\n"
            f"Obtenu  : {X_test.shape[1]}"
        )

    # --------------------------------------------------------
    # y
    # --------------------------------------------------------

    if y_test.ndim != 1:
        raise ValueError(
            f"y_test doit être 1D.\n"
            f"Shape obtenue : {y_test.shape}"
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            f"Nombre d'échantillons différent.\n"
            f"X_test : {len(X_test)}\n"
            f"y_test : {len(y_test)}"
        )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    if np.isnan(X_test).any():
        raise ValueError(
            "X_test contient des NaN."
        )

    if np.isnan(y_test).any():
        raise ValueError(
            "y_test contient des NaN."
        )

    # --------------------------------------------------------
    # Classes
    # --------------------------------------------------------

    unique_classes = np.unique(y_test)

    invalid_classes = [
        c for c in unique_classes
        if c not in CLASS_LABELS
    ]

    if invalid_classes:
        raise ValueError(
            f"Classes invalides dans y_test : "
            f"{invalid_classes}"
        )

    print("✓ X_test valide")
    print("✓ y_test valide")
    print(f"✓ Nombre de features : {X_test.shape[1]}")
    print(f"✓ Nombre d'échantillons : {X_test.shape[0]}")
    print(
        f"✓ Classes présentes : "
        f"{unique_classes}"
    )


# ============================================================
# 6. DISTRIBUTION TEST
# ============================================================

def print_class_distribution(y_test):

    print_header("DISTRIBUTION DES CLASSES TEST")

    total = len(y_test)

    for event in CLASS_LABELS:

        count = int(np.sum(y_test == event))

        percentage = (
            100.0 * count / total
            if total > 0
            else 0.0
        )

        print(
            f"Event {event}: "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


# ============================================================
# 7. CHARGEMENT DU MODÈLE
# ============================================================

def load_model():

    print_header("CHARGEMENT DU MODÈLE LIGHTGBM")

    check_file(
        MODEL_PATH,
        "Modèle LightGBM"
    )

    model = joblib.load(MODEL_PATH)

    print()
    print(f"✓ Modèle chargé : {type(model).__name__}")

    # --------------------------------------------------------
    # Vérification éventuelle des features
    # --------------------------------------------------------

    if hasattr(model, "n_features_in_"):

        print(
            f"Nombre de features du modèle : "
            f"{model.n_features_in_}"
        )

        if model.n_features_in_ != N_FEATURES:

            raise ValueError(
                f"\n"
                f"Nombre de features incompatible.\n"
                f"Modèle : {model.n_features_in_}\n"
                f"Test   : {N_FEATURES}"
            )

    return model


# ============================================================
# 8. PRÉDICTION
# ============================================================

def predict_test(model, X_test):

    print_header("PRÉDICTION SUR TEST")

    print(
        "ATTENTION :\n"
        "Le modèle est déjà entraîné.\n"
        "Aucun entraînement supplémentaire."
    )

    print()
    print("Prédiction en cours...")

    y_pred = model.predict(X_test)

    # --------------------------------------------------------
    # Conversion éventuelle
    # --------------------------------------------------------

    y_pred = np.asarray(y_pred)

    if y_pred.ndim > 1:

        if y_pred.shape[1] == 1:
            y_pred = y_pred.ravel()

        else:
            y_pred = np.argmax(
                y_pred,
                axis=1
            )

    y_pred = y_pred.astype(int)

    print()
    print(f"✓ Nombre de prédictions : {len(y_pred)}")
    print(f"✓ Shape : {y_pred.shape}")

    # --------------------------------------------------------
    # Probabilités
    # --------------------------------------------------------

    try:

        y_proba = model.predict_proba(X_test)

        y_proba = np.asarray(y_proba)

        print(
            f"✓ Shape probabilities : "
            f"{y_proba.shape}"
        )

    except Exception as e:

        print()
        print(
            "⚠ predict_proba indisponible : "
            f"{e}"
        )

        y_proba = None

    return y_pred, y_proba


# ============================================================
# 9. CALCUL MÉTRIQUES
# ============================================================

def calculate_metrics(y_test, y_pred):

    print_header("MÉTRIQUES TEST")

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_precision = precision_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        average="weighted",
        zero_division=0
    )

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

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        zero_division=0
    )

    print()
    print("Classification report :")
    print()
    print(report)

    metrics = {
        "dataset": "TEST",
        "task": "next_clinical_event",
        "n_samples": int(len(y_test)),
        "n_features": int(N_FEATURES),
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
                y_test,
                y_pred,
                labels=CLASS_LABELS,
                output_dict=True,
                zero_division=0
            )
        )
    }

    return metrics


# ============================================================
# 10. MATRICE DE CONFUSION
# ============================================================

def calculate_confusion_matrix(y_test, y_pred):

    print_header("MATRICE DE CONFUSION")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_LABELS
    )

    columns = [
        f"pred_event_{event}"
        for event in CLASS_LABELS
    ]

    index = [
        f"true_event_{event}"
        for event in CLASS_LABELS
    ]

    cm_df = pd.DataFrame(
        cm,
        index=index,
        columns=columns
    )

    print()
    print(cm_df)

    return cm_df


# ============================================================
# 11. DISTRIBUTION DES PRÉDICTIONS
# ============================================================

def print_prediction_distribution(y_pred):

    print_header("DISTRIBUTION DES PRÉDICTIONS")

    total = len(y_pred)

    for event in CLASS_LABELS:

        count = int(
            np.sum(y_pred == event)
        )

        percentage = (
            100.0 * count / total
            if total > 0
            else 0.0
        )

        print(
            f"Pred Event {event}: "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


# ============================================================
# 12. SAUVEGARDE PRÉDICTIONS
# ============================================================

def save_predictions(
    y_test,
    y_pred,
    y_proba
):

    print_header("SAUVEGARDE DES PRÉDICTIONS")

    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data = {
        "true_event": y_test,
        "pred_event": y_pred,
    }

    # --------------------------------------------------------
    # Ajouter probabilités
    # --------------------------------------------------------

    if y_proba is not None:

        n_classes = y_proba.shape[1]

        for event in range(n_classes):

            data[
                f"prob_event_{event}"
            ] = y_proba[:, event]

    predictions_df = pd.DataFrame(data)

    predictions_df.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print(
        f"✓ Prédictions sauvegardées :\n"
        f"{PREDICTIONS_PATH}"
    )

    print(
        f"Shape : "
        f"{predictions_df.shape}"
    )


# ============================================================
# 13. SAUVEGARDE MÉTRIQUES
# ============================================================

def save_metrics(metrics):

    print_header("SAUVEGARDE DES MÉTRIQUES")

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=4,
            ensure_ascii=False
        )

    print(
        f"✓ Métriques sauvegardées :\n"
        f"{METRICS_PATH}"
    )


# ============================================================
# 14. SAUVEGARDE MATRICE
# ============================================================

def save_confusion_matrix(cm_df):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    cm_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    print(
        f"✓ Matrice sauvegardée :\n"
        f"{CONFUSION_MATRIX_PATH}"
    )


# ============================================================
# 15. RÉSUMÉ FINAL
# ============================================================

def print_final_summary(
    y_test,
    metrics
):

    print()
    print("=" * 70)
    print("RÉSUMÉ FINAL — LIGHTGBM")
    print("NEXT CLINICAL EVENT")
    print("=" * 70)

    print()
    print("DATASET")

    print(
        f"TEST : "
        f"{len(y_test)} échantillons"
    )

    print(
        f"Features : "
        f"{N_FEATURES}"
    )

    print()
    print("MÉTRIQUES TEST")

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
    print("MODÈLE")

    print(MODEL_PATH)

    print()
    print("PRÉDICTIONS TEST")

    print(PREDICTIONS_PATH)

    print()
    print("MÉTRIQUES TEST")

    print(METRICS_PATH)

    print()
    print("CONFUSION MATRIX")

    print(CONFUSION_MATRIX_PATH)

    print()
    print("=" * 70)

    print(
        "✓ ÉVALUATION FINALE TERMINÉE"
    )

    print("=" * 70)


# ============================================================
# 16. MAIN
# ============================================================

def main():

    print()
    print("=" * 70)
    print("LIGHTGBM — ÉVALUATION FINALE SUR TEST")
    print("NEXT CLINICAL EVENT")
    print("=" * 70)

    print()
    print("ATTENTION :")
    print(
        "Le modèle LightGBM est déjà entraîné."
    )
    print(
        "Aucun entraînement supplémentaire ne sera effectué."
    )

    print()
    print("BASE DIRECTORY")
    print("-" * 70)
    print(BASE_DIR)

    # --------------------------------------------------------
    # Chargement TEST
    # --------------------------------------------------------

    X_test, y_test = load_test_data()

    # --------------------------------------------------------
    # Validation TEST
    # --------------------------------------------------------

    validate_test_data(
        X_test,
        y_test
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print_class_distribution(
        y_test
    )

    # --------------------------------------------------------
    # Chargement modèle
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Prédiction
    # --------------------------------------------------------

    y_pred, y_proba = predict_test(
        model,
        X_test
    )

    # --------------------------------------------------------
    # Distribution prédictions
    # --------------------------------------------------------

    print_prediction_distribution(
        y_pred
    )

    # --------------------------------------------------------
    # Métriques
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_test,
        y_pred
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    cm_df = calculate_confusion_matrix(
        y_test,
        y_pred
    )

    # --------------------------------------------------------
    # Sauvegardes
    # --------------------------------------------------------

    save_predictions(
        y_test,
        y_proba
    )

    save_metrics(
        metrics
    )

    save_confusion_matrix(
        cm_df
    )

    # --------------------------------------------------------
    # Résumé
    # --------------------------------------------------------

    print_final_summary(
        y_test,
        metrics
    )


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()