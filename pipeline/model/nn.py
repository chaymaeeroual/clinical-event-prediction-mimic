
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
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


################################################################################
# CONFIGURATION
################################################################################

BASE_DIR = Path(
    r"C:\Users\ADMIN\Desktop\pfaproject"
)

DATA_DIR = (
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
    / "decision_tree_next_event"
)

VALIDATION_PRED_DIR = (
    PREDICTIONS_DIR
    / "predictions"
    / "decision_tree_next_event"
    / "validation"
)

VALIDATION_METRICS_DIR = (
    PREDICTIONS_DIR
    / "metrics"
    / "decision_tree_next_event"
    / "validation"
)

FEATURE_DIR = (
    PREDICTIONS_DIR
    / "features"
    / "decision_tree_next_event"
)


################################################################################
# CREATE DIRECTORIES
################################################################################

MODEL_DIR.mkdir(parents=True, exist_ok=True)
VALIDATION_PRED_DIR.mkdir(parents=True, exist_ok=True)
VALIDATION_METRICS_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


################################################################################
# FILES
################################################################################

X_TRAIN_PATH = DATA_DIR / "X_train.npy"
Y_TRAIN_PATH = DATA_DIR / "y_event_train.npy"

X_VALIDATION_PATH = DATA_DIR / "X_validation.npy"
Y_VALIDATION_PATH = DATA_DIR / "y_event_validation.npy"

FEATURE_NAMES_PATH = DATA_DIR / "feature_names_train.txt"


################################################################################
# EXPECTED CONFIGURATION
################################################################################

EXPECTED_N_FEATURES = 66
EXPECTED_CLASSES = np.array([0, 1, 2, 3, 4, 5])

RANDOM_STATE = 42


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
# HEADER
################################################################################

print("=" * 80)
print("DECISION TREE - NEXT CLINICAL EVENT")
print("=" * 80)

print()
print("OBJECTIF")
print("-" * 80)
print("Prédire le prochain événement clinique.")

print()
print("TARGET")
print("-" * 80)
print("y_event = next_clinical_event")

print()
print("RÈGLES")
print("-" * 80)
print("✓ Aucune augmentation")
print("✓ Aucun SMOTE")
print("✓ Aucun scaling")
print("✓ Pas de séquences")
print("✓ TRAIN uniquement pour l'entraînement")
print("✓ VALIDATION uniquement pour évaluation / sélection")
print("✓ TEST NON UTILISÉ")


################################################################################
# LOAD TRAIN
################################################################################

print()
print("=" * 80)
print("CHARGEMENT TRAIN")
print("=" * 80)

X_train = np.load(X_TRAIN_PATH)
y_train = np.load(Y_TRAIN_PATH)

print()
print(f"X_train : {X_train.shape}")
print(f"y_train : {y_train.shape}")
print(f"X_train dtype : {X_train.dtype}")
print(f"y_train dtype : {y_train.dtype}")


################################################################################
# LOAD VALIDATION
################################################################################

print()
print("=" * 80)
print("CHARGEMENT VALIDATION")
print("=" * 80)

X_validation = np.load(X_VALIDATION_PATH)
y_validation = np.load(Y_VALIDATION_PATH)

print()
print(f"X_validation : {X_validation.shape}")
print(f"y_validation : {y_validation.shape}")
print(f"X_validation dtype : {X_validation.dtype}")
print(f"y_validation dtype : {y_validation.dtype}")


################################################################################
# VALIDATE SHAPES
################################################################################

print()
print("=" * 80)
print("VALIDATION DES DONNÉES")
print("=" * 80)

assert X_train.ndim == 2
assert X_validation.ndim == 2

assert X_train.shape[1] == EXPECTED_N_FEATURES
assert X_validation.shape[1] == EXPECTED_N_FEATURES

assert X_train.shape[0] == y_train.shape[0]
assert X_validation.shape[0] == y_validation.shape[0]

assert len(FEATURE_NAMES) == EXPECTED_N_FEATURES

assert not np.isnan(X_train).any()
assert not np.isnan(X_validation).any()

assert not np.isnan(y_train).any()
assert not np.isnan(y_validation).any()

print()
print("✓ X_train valide")
print("✓ y_train valide")
print("✓ X_validation valide")
print("✓ y_validation valide")

print()
print(f"Nombre de features : {EXPECTED_N_FEATURES}")


################################################################################
# CLASSES
################################################################################

print()
print("=" * 80)
print("DISTRIBUTION DES CLASSES")
print("=" * 80)

train_classes = np.unique(y_train)
validation_classes = np.unique(y_validation)

print()
print("Classes TRAIN :", train_classes)
print("Classes VALIDATION :", validation_classes)

assert np.all(np.isin(train_classes, EXPECTED_CLASSES))

print()
print("TRAIN")

train_counts = np.bincount(
    y_train,
    minlength=6
)

for event_id, count in enumerate(train_counts):

    percentage = (
        count / len(y_train) * 100
        if len(y_train) > 0
        else 0
    )

    print(
        f"Event {event_id}: "
        f"{count:4d} "
        f"({percentage:6.2f} %)"
    )

print()
print("VALIDATION")

validation_counts = np.bincount(
    y_validation,
    minlength=6
)

for event_id, count in enumerate(validation_counts):

    percentage = (
        count / len(y_validation) * 100
        if len(y_validation) > 0
        else 0
    )

    print(
        f"Event {event_id}: "
        f"{count:4d} "
        f"({percentage:6.2f} %)"
    )


################################################################################
# CLASS WEIGHTS
################################################################################

print()
print("=" * 80)
print("CLASS WEIGHTS - TRAIN UNIQUEMENT")
print("=" * 80)

n_train = len(y_train)
n_classes = 6

class_weights = {}

for class_id in EXPECTED_CLASSES:

    count = train_counts[class_id]

    if count > 0:
        weight = n_train / (
            n_classes * count
        )
    else:
        weight = 0.0

    class_weights[int(class_id)] = float(weight)

    print(
        f"Event {class_id}: "
        f"count={count} "
        f"weight={weight:.6f}"
    )


################################################################################
# SAVE CLASS WEIGHTS
################################################################################

class_weights_path = (
    VALIDATION_METRICS_DIR
    / "class_weights_train.json"
)

with open(
    class_weights_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        class_weights,
        f,
        indent=4
    )

print()
print(f"✓ Poids sauvegardés : {class_weights_path}")


################################################################################
# MODEL CONFIGURATION
################################################################################

print()
print("=" * 80)
print("PARAMÈTRES DECISION TREE")
print("=" * 80)

MODEL_PARAMS = {

    "criterion": "gini",

    "splitter": "best",

    "max_depth": 6,

    "min_samples_split": 10,

    "min_samples_leaf": 5,

    "max_features": None,

    "class_weight": "balanced",

    "random_state": RANDOM_STATE,
}

for key, value in MODEL_PARAMS.items():

    print(
        f"{key:22s}: {value}"
    )


################################################################################
# CREATE MODEL
################################################################################

print()
print("=" * 80)
print("CRÉATION DU MODÈLE")
print("=" * 80)

model = DecisionTreeClassifier(
    **MODEL_PARAMS
)

print()
print("✓ Modèle Decision Tree créé.")


################################################################################
# TRAIN
################################################################################

print()
print("=" * 80)
print("ENTRAÎNEMENT")
print("=" * 80)

print()
print(f"TRAIN      : {X_train.shape}")
print(f"VALIDATION : {X_validation.shape}")

print()
print("Entraînement sur TRAIN uniquement...")

model.fit(
    X_train,
    y_train
)

print()
print("✓ Entraînement terminé.")


################################################################################
# VALIDATION PREDICTION
################################################################################

print()
print("=" * 80)
print("ÉVALUATION VALIDATION")
print("=" * 80)

y_pred_validation = model.predict(
    X_validation
)

y_proba_validation = model.predict_proba(
    X_validation
)

print()
print(
    f"Nombre de prédictions : "
    f"{len(y_pred_validation)}"
)

print(
    f"Shape probabilities : "
    f"{y_proba_validation.shape}"
)


################################################################################
# METRICS
################################################################################

accuracy = accuracy_score(
    y_validation,
    y_pred_validation
)

balanced_accuracy = balanced_accuracy_score(
    y_validation,
    y_pred_validation
)

macro_precision = precision_score(
    y_validation,
    y_pred_validation,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_validation,
    y_pred_validation,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_validation,
    y_pred_validation,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_validation,
    y_pred_validation,
    average="weighted",
    zero_division=0
)


################################################################################
# PRINT METRICS
################################################################################

print()
print("MÉTRIQUES VALIDATION")
print("-" * 80)

print(
    f"Accuracy           : {accuracy:.4f}"
)

print(
    f"Balanced Accuracy  : {balanced_accuracy:.4f}"
)

print(
    f"Macro Precision    : {macro_precision:.4f}"
)

print(
    f"Macro Recall       : {macro_recall:.4f}"
)

print(
    f"Macro F1           : {macro_f1:.4f}"
)

print(
    f"Weighted F1        : {weighted_f1:.4f}"
)


################################################################################
# CLASSIFICATION REPORT
################################################################################

print()
print("Classification report :")
print()

report = classification_report(
    y_validation,
    y_pred_validation,
    labels=EXPECTED_CLASSES,
    zero_division=0
)

print(report)


################################################################################
# CONFUSION MATRIX
################################################################################

print()
print("=" * 80)
print("CONFUSION MATRIX")
print("=" * 80)

cm = confusion_matrix(
    y_validation,
    y_pred_validation,
    labels=EXPECTED_CLASSES
)

cm_columns = [
    f"pred_event_{i}"
    for i in EXPECTED_CLASSES
]

cm_index = [
    f"true_event_{i}"
    for i in EXPECTED_CLASSES
]

cm_df = pd.DataFrame(
    cm,
    index=cm_index,
    columns=cm_columns
)

print()
print(cm_df)


################################################################################
# SAVE CONFUSION MATRIX
################################################################################

confusion_path = (
    VALIDATION_METRICS_DIR
    / "confusion_matrix.csv"
)

cm_df.to_csv(
    confusion_path,
    index=True
)

print()
print(
    f"✓ Matrice sauvegardée : "
    f"{confusion_path}"
)


################################################################################
# SAVE PREDICTIONS
################################################################################

prediction_df = pd.DataFrame({

    "true_event":
        y_validation.astype(int),

    "predicted_event":
        y_pred_validation.astype(int),
})

for class_id in EXPECTED_CLASSES:

    prediction_df[
        f"prob_event_{class_id}"
    ] = y_proba_validation[:, class_id]


prediction_path = (
    VALIDATION_PRED_DIR
    / "validation_predictions.csv"
)

prediction_df.to_csv(
    prediction_path,
    index=False
)

print()
print(
    f"✓ Prédictions sauvegardées : "
    f"{prediction_path}"
)

print(
    f"Shape : "
    f"{prediction_df.shape}"
)


################################################################################
# SAVE METRICS
################################################################################

metrics = {

    "model": "DecisionTreeClassifier",

    "target": "next_clinical_event",

    "dataset": "validation",

    "n_train_samples": int(len(y_train)),

    "n_validation_samples":
        int(len(y_validation)),

    "n_features":
        int(EXPECTED_N_FEATURES),

    "classes":
        EXPECTED_CLASSES.tolist(),

    "accuracy":
        float(accuracy),

    "balanced_accuracy":
        float(balanced_accuracy),

    "macro_precision":
        float(macro_precision),

    "macro_recall":
        float(macro_recall),

    "macro_f1":
        float(macro_f1),

    "weighted_f1":
        float(weighted_f1),

    "parameters":
        MODEL_PARAMS,

    "class_weights":
        class_weights,
}


metrics_path = (
    VALIDATION_METRICS_DIR
    / "validation_metrics.json"
)

with open(
    metrics_path,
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
    f"{metrics_path}"
)


################################################################################
# FEATURE IMPORTANCE
################################################################################

print()
print("=" * 80)
print("FEATURE IMPORTANCE")
print("=" * 80)

feature_importance_df = pd.DataFrame({

    "feature":
        FEATURE_NAMES,

    "importance":
        model.feature_importances_,
})

feature_importance_df = (
    feature_importance_df
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)

print()
print(
    feature_importance_df.to_string(
        index=False
    )
)


################################################################################
# SAVE FEATURE IMPORTANCE
################################################################################

feature_importance_path = (
    FEATURE_DIR
    / "feature_importance.csv"
)

feature_importance_df.to_csv(
    feature_importance_path,
    index=False
)

print()
print(
    f"✓ Feature importance sauvegardée : "
    f"{feature_importance_path}"
)


################################################################################
# SAVE FEATURE NAMES
################################################################################

feature_names_output = (
    MODEL_DIR
    / "feature_names.txt"
)

with open(
    feature_names_output,
    "w",
    encoding="utf-8"
) as f:

    for index, feature in enumerate(
        FEATURE_NAMES
    ):

        f.write(
            f"{index:03d} : {feature}\n"
        )

print()
print(
    f"✓ Feature names sauvegardés : "
    f"{feature_names_output}"
)


################################################################################
# SAVE PARAMETERS
################################################################################

parameters_path = (
    MODEL_DIR
    / "parameters.json"
)

with open(
    parameters_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        MODEL_PARAMS,
        f,
        indent=4
    )

print()
print(
    f"✓ Paramètres sauvegardés : "
    f"{parameters_path}"
)


################################################################################
# SAVE MODEL
################################################################################

import joblib

model_path = (
    MODEL_DIR
    / "next_event.joblib"
)

joblib.dump(
    model,
    model_path
)

print()
print(
    f"✓ Modèle sauvegardé : "
    f"{model_path}"
)


################################################################################
# FINAL SUMMARY
################################################################################

print()
print("=" * 80)
print("DECISION TREE - TERMINÉ")
print("=" * 80)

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

print(
    f"Accuracy          : {accuracy:.4f}"
)

print(
    f"Macro F1          : {macro_f1:.4f}"
)

print(
    f"Balanced Accuracy : {balanced_accuracy:.4f}"
)

print()

print("TEST")
print(
    "NON UTILISÉ À CETTE ÉTAPE"
)

print()

print("MODÈLE")
print(model_path)

print()

print("PRÉDICTIONS VALIDATION")
print(prediction_path)

print()

print("MÉTRIQUES VALIDATION")
print(metrics_path)

print()

print("FEATURE IMPORTANCE")
print(feature_importance_path)

print()

print("=" * 80)
print("IMPORTANT")
print("=" * 80)

print()
print("✓ Aucun SMOTE")
print("✓ Aucun scaling")
print("✓ Aucune augmentation")
print("✓ Aucun entraînement sur VALIDATION")
print("✓ Aucun accès au TEST")
print("✓ TEST réservé à l'évaluation finale")
print()
print("✓ Decision Tree évalué uniquement sur VALIDATION")
print("=" * 80)