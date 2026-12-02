


from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight


warnings.filterwarnings("ignore")


################################################################################
# PATHS
################################################################################

BASE_DIR = Path(
    r"C:\Users\ADMIN\Desktop\pfaproject"
)

XY_DIR = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "x_y"
)

PREDICTIONS_DIR = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "predictions"
)

MODEL_DIR = (
    PREDICTIONS_DIR
    / "models"
    / "random_forest_next_event"
)

PRED_DIR = (
    PREDICTIONS_DIR
    / "predictions"
    / "random_forest_next_event"
)

METRICS_DIR = (
    PREDICTIONS_DIR
    / "metrics"
    / "random_forest_next_event"
)

FEATURE_DIR = (
    PREDICTIONS_DIR
    / "features"
    / "random_forest_next_event"
)


################################################################################
# CREATE DIRECTORIES
################################################################################

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PRED_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


################################################################################
# FILES
################################################################################

X_TRAIN_PATH = XY_DIR / "X_train.npy"
Y_TRAIN_PATH = XY_DIR / "y_event_train.npy"

X_VAL_PATH = XY_DIR / "X_validation.npy"
Y_VAL_PATH = XY_DIR / "y_event_validation.npy"

X_TEST_PATH = XY_DIR / "X_test.npy"
Y_TEST_PATH = XY_DIR / "y_event_test.npy"


################################################################################
# FEATURE NAMES
################################################################################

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


################################################################################
# EXPECTED VALUES
################################################################################

EXPECTED_FEATURES = 66

EXPECTED_CLASSES = np.array([0, 1, 2, 3, 4, 5])


################################################################################
# UTILITY FUNCTIONS
################################################################################


def print_header(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def load_dataset():
    """
    Charge les six fichiers X/Y.
    """

    print_header("LOAD DATASETS")

    X_train = np.load(X_TRAIN_PATH)
    y_train = np.load(Y_TRAIN_PATH)

    X_val = np.load(X_VAL_PATH)
    y_val = np.load(Y_VAL_PATH)

    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)

    print()
    print("TRAIN")
    print("X_train :", X_train.shape)
    print("y_train :", y_train.shape)

    print()
    print("VALIDATION")
    print("X_val   :", X_val.shape)
    print("y_val   :", y_val.shape)

    print()
    print("TEST")
    print("X_test  :", X_test.shape)
    print("y_test  :", y_test.shape)

    return X_train, y_train, X_val, y_val, X_test, y_test


################################################################################


def validate_dataset(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
):
    """
    Vérifie les dimensions, NaN et classes.
    """

    print_header("DATASET VALIDATION")

    datasets = [
        ("TRAIN", X_train, y_train),
        ("VALIDATION", X_val, y_val),
        ("TEST", X_test, y_test),
    ]

    for name, X, y in datasets:

        print()
        print(name)

        if X.ndim != 2:
            raise ValueError(
                f"{name}: X doit être 2D."
            )

        if X.shape[1] != EXPECTED_FEATURES:
            raise ValueError(
                f"{name}: nombre de features incorrect : "
                f"{X.shape[1]} != {EXPECTED_FEATURES}"
            )

        if len(X) != len(y):
            raise ValueError(
                f"{name}: X et y n'ont pas la même longueur."
            )

        if np.isnan(X).any():
            raise ValueError(
                f"{name}: X contient des NaN."
            )

        if np.isnan(y).any():
            raise ValueError(
                f"{name}: y contient des NaN."
            )

        print("X shape :", X.shape)
        print("y shape :", y.shape)
        print("✓ X valide")
        print("✓ y valide")

    if len(FEATURE_NAMES) != EXPECTED_FEATURES:
        raise ValueError(
            "Nombre de noms de features incorrect."
        )

    print()
    print("Nombre de features :", len(FEATURE_NAMES))

    print()
    print("✓ Tous les datasets sont valides.")


################################################################################


def print_class_distribution(name, y):
    """
    Affiche la distribution des classes.
    """

    print()
    print("-" * 70)
    print(name)
    print("-" * 70)

    classes, counts = np.unique(
        y,
        return_counts=True
    )

    total = len(y)

    for event, count in zip(classes, counts):

        percentage = (
            100.0 * count / total
        )

        print(
            f"Event {event}: "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


################################################################################


def calculate_class_weights(y_train):
    """
    Calcule les poids de classes UNIQUEMENT sur TRAIN.
    """

    print_header("CLASS WEIGHTS - TRAIN ONLY")

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    class_weights = {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }

    for c in EXPECTED_CLASSES:

        if c in class_weights:
            print(
                f"Event {c} : "
                f"count={np.sum(y_train == c)} "
                f"weight={class_weights[c]:.6f}"
            )
        else:
            print(
                f"Event {c} : "
                f"count=0 "
                f"weight=N/A"
            )

    weights_path = (
        METRICS_DIR
        / "class_weights_train.json"
    )

    with open(
        weights_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            class_weights,
            f,
            indent=4,
        )

    print()
    print("✓ Poids sauvegardés :")
    print(weights_path)

    return class_weights


################################################################################


def build_model(class_weights):
    """
    Crée le Random Forest.
    """

    print_header("BUILD RANDOM FOREST")

    #
    # Paramètres volontairement raisonnables
    # pour seulement 544 observations.
    #
    model = RandomForestClassifier(
        n_estimators=500,

        max_depth=8,

        min_samples_split=8,

        min_samples_leaf=3,

        max_features="sqrt",

        class_weight=class_weights,

        bootstrap=True,

        random_state=42,

        n_jobs=-1,

        criterion="gini",
    )

    print("Paramètres :")
    print("n_estimators       :", 500)
    print("max_depth          :", 8)
    print("min_samples_split  :", 8)
    print("min_samples_leaf   :", 3)
    print("max_features       : sqrt")
    print("class_weight       : balanced / TRAIN")
    print("bootstrap          : True")
    print("criterion          : gini")
    print("random_state       : 42")
    print("n_jobs             : -1")

    print()
    print("✓ Modèle Random Forest créé.")

    return model


################################################################################


def evaluate_model(
    model,
    X,
    y,
    dataset_name,
):
    """
    Évalue le modèle.
    """

    print_header(
        f"EVALUATION - {dataset_name}"
    )

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions,
    )

    macro_precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print()
    print("Nombre de prédictions :", len(predictions))
    print("Shape probabilities   :", probabilities.shape)

    print()
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Balanced Accuracy  : {balanced_accuracy:.4f}")
    print(f"Macro Precision    : {macro_precision:.4f}")
    print(f"Macro Recall       : {macro_recall:.4f}")
    print(f"Macro F1           : {macro_f1:.4f}")
    print(f"Weighted F1        : {weighted_f1:.4f}")

    print()
    print("Classification report :")

    report = classification_report(
        y,
        predictions,
        labels=EXPECTED_CLASSES,
        zero_division=0,
    )

    print(report)

    cm = confusion_matrix(
        y,
        predictions,
        labels=EXPECTED_CLASSES,
    )

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"true_event_{c}"
            for c in EXPECTED_CLASSES
        ],
        columns=[
            f"pred_event_{c}"
            for c in EXPECTED_CLASSES
        ],
    )

    print()
    print("Confusion matrix :")
    print(cm_df)

    metrics = {
        "dataset": dataset_name,
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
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
    }

    return (
        predictions,
        probabilities,
        metrics,
        cm_df,
    )


################################################################################


def save_predictions(
    dataset_name,
    predictions,
    probabilities,
):
    """
    Sauvegarde les prédictions et probabilités.
    """

    df = pd.DataFrame()

    df["predicted_event"] = predictions

    for c in EXPECTED_CLASSES:
        df[
            f"prob_event_{c}"
        ] = probabilities[:, c]

    output_path = (
        PRED_DIR
        / f"{dataset_name.lower()}_predictions.csv"
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print()
    print("✓ Prédictions sauvegardées :")
    print(output_path)

    print("Shape :", df.shape)

    return output_path


################################################################################


def save_metrics(
    dataset_name,
    metrics,
):
    """
    Sauvegarde les métriques JSON.
    """

    output_path = (
        METRICS_DIR
        / f"{dataset_name.lower()}_metrics.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metrics,
            f,
            indent=4,
        )

    print()
    print("✓ Métriques sauvegardées :")
    print(output_path)

    return output_path


################################################################################


def save_confusion_matrix(
    dataset_name,
    cm_df,
):
    """
    Sauvegarde la matrice de confusion.
    """

    output_path = (
        METRICS_DIR
        / f"{dataset_name.lower()}_confusion_matrix.csv"
    )

    cm_df.to_csv(
        output_path
    )

    print()
    print("✓ Matrice sauvegardée :")
    print(output_path)

    return output_path


################################################################################


def save_feature_importance(model):
    """
    Sauvegarde l'importance des 66 features.
    """

    print_header("FEATURE IMPORTANCE")

    importance = model.feature_importances_

    feature_df = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "importance": importance,
        }
    )

    feature_df = feature_df.sort_values(
        by="importance",
        ascending=False,
    ).reset_index(drop=True)

    print(
        feature_df.to_string(
            index=False
        )
    )

    output_path = (
        FEATURE_DIR
        / "feature_importance.csv"
    )

    feature_df.to_csv(
        output_path,
        index=False,
    )

    print()
    print("✓ Feature importance sauvegardée :")
    print(output_path)

    return feature_df


################################################################################


def save_model(model):
    """
    Sauvegarde le modèle Random Forest.
    """

    joblib_path = (
        MODEL_DIR
        / "next_event.joblib"
    )

    joblib.dump(
        model,
        joblib_path,
    )

    print()
    print("✓ Modèle joblib sauvegardé :")
    print(joblib_path)

    #
    # Sauvegarde également les paramètres
    #
    params_path = (
        MODEL_DIR
        / "parameters.json"
    )

    params = model.get_params()

    with open(
        params_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            params,
            f,
            indent=4,
            default=str,
        )

    print()
    print("✓ Paramètres sauvegardés :")
    print(params_path)

    #
    # Sauvegarde ordre features
    #
    feature_names_path = (
        MODEL_DIR
        / "feature_names.txt"
    )

    with open(
        feature_names_path,
        "w",
        encoding="utf-8",
    ) as f:

        for i, feature in enumerate(
            FEATURE_NAMES
        ):
            f.write(
                f"{i:03d} : {feature}\n"
            )

    print()
    print("✓ Feature names sauvegardés :")
    print(feature_names_path)

    return joblib_path


################################################################################


def print_comparison(
    validation_metrics,
    test_metrics,
):
    """
    Résumé final.
    """

    print_header("FINAL RANDOM FOREST RESULTS")

    print()
    print("TRAIN")
    print("X : (544, 66)")
    print("y : (544,)")

    print()
    print("VALIDATION")
    print("X : (111, 66)")
    print("y : (111,)")
    print(
        f"Accuracy : "
        f"{validation_metrics['accuracy']:.4f}"
    )
    print(
        f"Macro F1 : "
        f"{validation_metrics['macro_f1']:.4f}"
    )
    print(
        f"Balanced Accuracy : "
        f"{validation_metrics['balanced_accuracy']:.4f}"
    )

    print()
    print("TEST")
    print("X : (82, 66)")
    print("y : (82,)")
    print(
        f"Accuracy : "
        f"{test_metrics['accuracy']:.4f}"
    )
    print(
        f"Macro F1 : "
        f"{test_metrics['macro_f1']:.4f}"
    )
    print(
        f"Balanced Accuracy : "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print()
    print("=" * 80)
    print("IMPORTANT")
    print("=" * 80)

    print(
        """
Le TEST a été utilisé uniquement pour l'évaluation finale.

Aucune donnée de TEST n'a été utilisée pour entraîner
ou sélectionner le modèle.
"""
    )


################################################################################
# MAIN
################################################################################


def main():

    print_header(
        "RANDOM FOREST - NEXT CLINICAL EVENT"
    )

    print(
        """
OBJECTIF
--------
Prédire le prochain événement clinique.

TARGET
------
y_event = next_clinical_event

RÈGLES
------
✓ Aucune augmentation
✓ Aucun SMOTE
✓ Aucun scaling
✓ Pas de séquences
✓ TRAIN uniquement pour l'entraînement
✓ VALIDATION pour évaluation/sélection
✓ TEST uniquement pour l'évaluation finale
"""
    )

    ############################################################################
    # LOAD
    ############################################################################

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    ) = load_dataset()

    ############################################################################
    # VALIDATE
    ############################################################################

    validate_dataset(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )

    ############################################################################
    # CLASS DISTRIBUTION
    ############################################################################

    print_header(
        "CLASS DISTRIBUTION"
    )

    print_class_distribution(
        "TRAIN",
        y_train,
    )

    print_class_distribution(
        "VALIDATION",
        y_val,
    )

    print_class_distribution(
        "TEST",
        y_test,
    )

    ############################################################################
    # CLASS WEIGHTS
    ############################################################################

    class_weights = calculate_class_weights(
        y_train
    )

    ############################################################################
    # MODEL
    ############################################################################

    model = build_model(
        class_weights
    )

    ############################################################################
    # TRAIN
    ############################################################################

    print_header(
        "TRAIN RANDOM FOREST"
    )

    print(
        "TRAIN :",
        X_train.shape,
    )

    print(
        "VALIDATION :",
        X_val.shape,
    )

    print()
    print("Entraînement sur TRAIN uniquement...")

    model.fit(
        X_train,
        y_train,
    )

    print()
    print("✓ Entraînement terminé.")

    ############################################################################
    # VALIDATION
    ############################################################################

    (
        val_predictions,
        val_probabilities,
        val_metrics,
        val_cm,
    ) = evaluate_model(
        model,
        X_val,
        y_val,
        "VALIDATION",
    )

    save_predictions(
        "validation",
        val_predictions,
        val_probabilities,
    )

    save_metrics(
        "validation",
        val_metrics,
    )

    save_confusion_matrix(
        "validation",
        val_cm,
    )

    ############################################################################
    # TEST
    ############################################################################

    print_header(
        "FINAL TEST EVALUATION"
    )

    print(
        """
IMPORTANT :
Le TEST n'est utilisé qu'ici,
après la sélection/évaluation sur VALIDATION.
"""
    )

    (
        test_predictions,
        test_probabilities,
        test_metrics,
        test_cm,
    ) = evaluate_model(
        model,
        X_test,
        y_test,
        "TEST",
    )

    save_predictions(
        "test",
        test_predictions,
        test_probabilities,
    )

    save_metrics(
        "test",
        test_metrics,
    )

    save_confusion_matrix(
        "test",
        test_cm,
    )

    ############################################################################
    # FEATURE IMPORTANCE
    ############################################################################

    save_feature_importance(
        model
    )

    ############################################################################
    # SAVE MODEL
    ############################################################################

    model_path = save_model(
        model
    )

    ############################################################################
    # FINAL SUMMARY
    ############################################################################

    print_comparison(
        val_metrics,
        test_metrics,
    )

    print()
    print("=" * 80)
    print("RANDOM FOREST TERMINÉ")
    print("=" * 80)

    print()
    print("MODÈLE")
    print(model_path)

    print()
    print("PRÉDICTIONS TEST")
    print(
        PRED_DIR
        / "test_predictions.csv"
    )

    print()
    print("MÉTRIQUES TEST")
    print(
        METRICS_DIR
        / "test_metrics.json"
    )

    print()
    print("FEATURE IMPORTANCE")
    print(
        FEATURE_DIR
        / "feature_importance.csv"
    )


################################################################################
# ENTRY POINT
################################################################################


if __name__ == "__main__":
    main()