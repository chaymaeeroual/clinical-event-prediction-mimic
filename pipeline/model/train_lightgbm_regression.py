# ============================================================
# LIGHTGBM REGRESSOR
# TIME TO NEXT CLINICAL EVENT
# ============================================================
#
# OBJECTIF
# --------
# Prédire le temps jusqu'au prochain événement clinique.
#
# TARGET
# ------
# y_time_seconds
#
# RÈGLES
# ------
# ✓ Aucune augmentation
# ✓ Aucun SMOTE
# ✓ Aucun scaling
# ✓ Pas de séquences
# ✓ TRAIN uniquement pour entraînement
# ✓ VALIDATION uniquement pour early stopping / sélection
# ✓ TEST NON UTILISÉ
#
# ============================================================

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

import lightgbm as lgb
from lightgbm import LGBMRegressor


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

MODEL_READY_DIR = DATA_DIR / "model_ready"

XY_DIR = MODEL_READY_DIR / "x_y"


# ============================================================
# INPUT FILES
# ============================================================

X_TRAIN_PATH = XY_DIR / "X_train.npy"

Y_TRAIN_PATH = XY_DIR / "y_time_seconds_train.npy"

X_VALIDATION_PATH = XY_DIR / "X_validation.npy"

Y_VALIDATION_PATH = XY_DIR / "y_time_seconds_validation.npy"


# ============================================================
# IMPORTANT :
# TEST N'EST PAS CHARGÉ DANS CE SCRIPT
# ============================================================

X_TEST_PATH = XY_DIR / "X_test.npy"
Y_TEST_PATH = XY_DIR / "y_time_seconds_test.npy"


# ============================================================
# FEATURE NAMES
# ============================================================

FEATURE_NAMES_PATH = XY_DIR / "feature_names_train.txt"


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_ROOT = (
    MODEL_READY_DIR
    / "predictions"
)


MODEL_DIR = (
    OUTPUT_ROOT
    / "models"
    / "lightgbm_regression"
    / "time_to_next_event"
)


PREDICTIONS_DIR = (
    OUTPUT_ROOT
    / "predictions"
    / "lightgbm_regression"
    / "time_to_next_event"
    / "validation"
)


METRICS_DIR = (
    OUTPUT_ROOT
    / "metrics"
    / "lightgbm_regression"
    / "time_to_next_event"
    / "validation"
)


FEATURES_DIR = (
    OUTPUT_ROOT
    / "features"
    / "lightgbm_regression"
    / "time_to_next_event"
)


# ============================================================
# CREATE DIRECTORIES
# ============================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

METRICS_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_FEATURES = 66

RANDOM_STATE = 42


# ============================================================
# FEATURE LIST
# ============================================================

EXPECTED_FEATURE_NAMES = [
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
# PRINT HEADER
# ============================================================

def print_header():

    print()
    print("=" * 70)
    print("LIGHTGBM REGRESSOR")
    print("TIME TO NEXT CLINICAL EVENT")
    print("=" * 70)

    print()
    print("OBJECTIF")
    print("--------")
    print("Prédire le temps jusqu'au prochain événement clinique.")

    print()
    print("TARGET")
    print("------")
    print("y_time_seconds")

    print()
    print("RÈGLES")
    print("------")
    print("✓ Aucune augmentation")
    print("✓ Aucun SMOTE")
    print("✓ Aucun scaling")
    print("✓ Pas de séquences")
    print("✓ TRAIN uniquement pour entraînement")
    print("✓ VALIDATION uniquement pour sélection / early stopping")
    print("✓ TEST NON UTILISÉ")


# ============================================================
# FILE CHECK
# ============================================================

def check_file(path):

    if not path.exists():

        raise FileNotFoundError(
            f"\nFichier introuvable :\n{path}"
        )

    print(f"✓ {path.name}")
    print(f"  Path : {path}")


# ============================================================
# LOAD NUMPY
# ============================================================

def load_numpy(path):

    check_file(path)

    data = np.load(path)

    return data


# ============================================================
# LOAD FEATURE NAMES
# ============================================================

def load_feature_names():

    print()
    print("=" * 70)
    print("CHARGEMENT DES FEATURE NAMES")
    print("=" * 70)

    # --------------------------------------------------------
    # Try file first
    # --------------------------------------------------------

    if FEATURE_NAMES_PATH.exists():

        print(
            f"✓ Fichier feature names trouvé :\n"
            f"{FEATURE_NAMES_PATH}"
        )

        with open(
            FEATURE_NAMES_PATH,
            "r",
            encoding="utf-8"
        ) as f:

            names = [
                line.strip()
                for line in f
                if line.strip()
            ]

        if len(names) == EXPECTED_FEATURES:

            print(
                f"✓ Nombre de features : {len(names)}"
            )

            return names

        print(
            f"⚠ Le fichier contient {len(names)} "
            f"features au lieu de {EXPECTED_FEATURES}."
        )

        print(
            "⚠ Utilisation de la liste de référence."
        )

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    if len(EXPECTED_FEATURE_NAMES) != EXPECTED_FEATURES:

        raise ValueError(
            "La liste EXPECTED_FEATURE_NAMES "
            "ne contient pas 66 features."
        )

    print(
        f"✓ Liste de référence utilisée : "
        f"{len(EXPECTED_FEATURE_NAMES)} features"
    )

    return EXPECTED_FEATURE_NAMES.copy()


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset(
    X,
    y,
    name
):

    print()
    print("-" * 70)
    print(name)
    print("-" * 70)

    print(
        f"X shape : {X.shape}"
    )

    print(
        f"X dtype : {X.dtype}"
    )

    print(
        f"y shape : {y.shape}"
    )

    print(
        f"y dtype : {y.dtype}"
    )

    # --------------------------------------------------------
    # X dimensions
    # --------------------------------------------------------

    if X.ndim != 2:

        raise ValueError(
            f"{name}: X doit être 2D."
        )

    # --------------------------------------------------------
    # Number of features
    # --------------------------------------------------------

    if X.shape[1] != EXPECTED_FEATURES:

        raise ValueError(
            f"{name}: nombre de features incorrect.\n"
            f"Attendu : {EXPECTED_FEATURES}\n"
            f"Trouvé : {X.shape[1]}"
        )

    # --------------------------------------------------------
    # y dimensions
    # --------------------------------------------------------

    if y.ndim != 1:

        raise ValueError(
            f"{name}: y doit être 1D."
        )

    # --------------------------------------------------------
    # Same number samples
    # --------------------------------------------------------

    if X.shape[0] != y.shape[0]:

        raise ValueError(
            f"{name}: X et y n'ont pas le même nombre "
            f"d'échantillons.\n"
            f"X : {X.shape[0]}\n"
            f"y : {y.shape[0]}"
        )

    # --------------------------------------------------------
    # NaN X
    # --------------------------------------------------------

    if np.isnan(X).any():

        raise ValueError(
            f"{name}: X contient des NaN."
        )

    # --------------------------------------------------------
    # Infinite X
    # --------------------------------------------------------

    if np.isinf(X).any():

        raise ValueError(
            f"{name}: X contient des valeurs infinies."
        )

    # --------------------------------------------------------
    # NaN y
    # --------------------------------------------------------

    if np.isnan(y).any():

        raise ValueError(
            f"{name}: y contient des NaN."
        )

    # --------------------------------------------------------
    # Infinite y
    # --------------------------------------------------------

    if np.isinf(y).any():

        raise ValueError(
            f"{name}: y contient des valeurs infinies."
        )

    # --------------------------------------------------------
    # Negative time
    # --------------------------------------------------------

    negative_count = np.sum(y < 0)

    if negative_count > 0:

        raise ValueError(
            f"{name}: y contient {negative_count} "
            f"valeurs négatives.\n"
            f"Un temps jusqu'au prochain événement "
            f"ne devrait pas être négatif."
        )

    print("✓ X valide")

    print("✓ y valide")

    print(
        f"✓ Nombre de features : {X.shape[1]}"
    )

    print(
        f"✓ Nombre d'échantillons : {X.shape[0]}"
    )

    print("✓ Aucun NaN")

    print("✓ Aucune valeur infinie")

    print("✓ Aucun temps négatif")


# ============================================================
# TARGET DIAGNOSTIC
# ============================================================

def print_target_statistics(
    y_train,
    y_validation
):

    print()
    print("=" * 70)
    print("DIAGNOSTIC DE LA CIBLE TEMPORELLE")
    print("=" * 70)

    # ========================================================
    # TRAIN
    # ========================================================

    print()
    print("TRAIN")
    print("-" * 70)

    print(
        f"Nombre : {len(y_train)}"
    )

    print(
        f"Minimum : {np.min(y_train):.2f} secondes"
    )

    print(
        f"Maximum : {np.max(y_train):.2f} secondes"
    )

    print(
        f"Moyenne : {np.mean(y_train):.2f} secondes"
    )

    print(
        f"Médiane : {np.median(y_train):.2f} secondes"
    )

    print(
        f"Écart-type : {np.std(y_train):.2f} secondes"
    )

    print(
        f"Q1 : {np.percentile(y_train, 25):.2f} secondes"
    )

    print(
        f"Q3 : {np.percentile(y_train, 75):.2f} secondes"
    )

    print(
        f"Zeros : {np.sum(y_train == 0)}"
    )

    # ========================================================
    # VALIDATION
    # ========================================================

    print()
    print("VALIDATION")
    print("-" * 70)

    print(
        f"Nombre : {len(y_validation)}"
    )

    print(
        f"Minimum : {np.min(y_validation):.2f} secondes"
    )

    print(
        f"Maximum : {np.max(y_validation):.2f} secondes"
    )

    print(
        f"Moyenne : {np.mean(y_validation):.2f} secondes"
    )

    print(
        f"Médiane : {np.median(y_validation):.2f} secondes"
    )

    print(
        f"Écart-type : {np.std(y_validation):.2f} secondes"
    )

    print(
        f"Q1 : {np.percentile(y_validation, 25):.2f} secondes"
    )

    print(
        f"Q3 : {np.percentile(y_validation, 75):.2f} secondes"
    )

    print(
        f"Zeros : {np.sum(y_validation == 0)}"
    )


# ============================================================
# CONVERT SECONDS TO READABLE FORMAT
# ============================================================

def seconds_to_readable(seconds):

    seconds = float(seconds)

    days = int(seconds // 86400)

    seconds %= 86400

    hours = int(seconds // 3600)

    seconds %= 3600

    minutes = int(seconds // 60)

    seconds = int(seconds % 60)

    return (
        f"{days}j "
        f"{hours:02d}h "
        f"{minutes:02d}m "
        f"{seconds:02d}s"
    )


# ============================================================
# REGRESSION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    median_ae = median_absolute_error(
        y_true,
        y_pred
    )

    r2 = r2_score(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # MAE in hours
    # --------------------------------------------------------

    mae_hours = mae / 3600.0

    rmse_hours = rmse / 3600.0

    median_ae_hours = median_ae / 3600.0

    # --------------------------------------------------------
    # Mean Absolute Percentage Error
    #
    # Exclude zero targets because division by zero
    # is undefined.
    # --------------------------------------------------------

    non_zero = y_true != 0

    if np.any(non_zero):

        mape = np.mean(
            np.abs(
                (
                    y_true[non_zero]
                    - y_pred[non_zero]
                )
                / y_true[non_zero]
            )
        ) * 100.0

    else:

        mape = np.nan

    # --------------------------------------------------------
    # Symmetric MAPE
    # --------------------------------------------------------

    denominator = (
        np.abs(y_true)
        + np.abs(y_pred)
    )

    valid = denominator != 0

    if np.any(valid):

        smape = np.mean(
            2.0
            * np.abs(
                y_pred[valid]
                - y_true[valid]
            )
            / denominator[valid]
        ) * 100.0

    else:

        smape = np.nan

    return {

        "mae_seconds": float(mae),

        "mae_hours": float(mae_hours),

        "rmse_seconds": float(rmse),

        "rmse_hours": float(rmse_hours),

        "median_absolute_error_seconds": float(
            median_ae
        ),

        "median_absolute_error_hours": float(
            median_ae_hours
        ),

        "r2": float(r2),

        "mape_percent": (
            None
            if np.isnan(mape)
            else float(mape)
        ),

        "smape_percent": (
            None
            if np.isnan(smape)
            else float(smape)
        ),
    }


# ============================================================
# PRINT METRICS
# ============================================================

def print_metrics(
    metrics,
    dataset_name
):

    print()
    print("=" * 70)

    print(
        f"MÉTRIQUES {dataset_name}"
    )

    print("=" * 70)

    print(
        f"MAE              : "
        f"{metrics['mae_seconds']:.2f} secondes"
    )

    print(
        f"MAE              : "
        f"{metrics['mae_hours']:.2f} heures"
    )

    print(
        f"RMSE             : "
        f"{metrics['rmse_seconds']:.2f} secondes"
    )

    print(
        f"RMSE             : "
        f"{metrics['rmse_hours']:.2f} heures"
    )

    print(
        f"Median AE        : "
        f"{metrics['median_absolute_error_seconds']:.2f} secondes"
    )

    print(
        f"Median AE        : "
        f"{metrics['median_absolute_error_hours']:.2f} heures"
    )

    print(
        f"R²               : "
        f"{metrics['r2']:.4f}"
    )

    if metrics["mape_percent"] is not None:

        print(
            f"MAPE             : "
            f"{metrics['mape_percent']:.2f} %"
        )

    else:

        print(
            "MAPE             : N/A"
        )

    if metrics["smape_percent"] is not None:

        print(
            f"sMAPE            : "
            f"{metrics['smape_percent']:.2f} %"
        )

    else:

        print(
            "sMAPE            : N/A"
        )


# ============================================================
# SAVE JSON
# ============================================================

def save_json(
    data,
    path
):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print_header()

    # ========================================================
    # PATHS
    # ========================================================

    print()
    print("=" * 70)
    print("BASE DIRECTORY")
    print("=" * 70)

    print(BASE_DIR)

    print()
    print("=" * 70)
    print("INPUT DIRECTORY")
    print("=" * 70)

    print(XY_DIR)

    # ========================================================
    # LOAD TRAIN
    # ========================================================

    print()
    print("=" * 70)
    print("CHARGEMENT TRAIN")
    print("=" * 70)

    X_train = load_numpy(
        X_TRAIN_PATH
    )

    y_train = load_numpy(
        Y_TRAIN_PATH
    )

    print()
    print(
        f"X_train : {X_train.shape}"
    )

    print(
        f"y_train : {y_train.shape}"
    )

    print(
        f"X_train dtype : {X_train.dtype}"
    )

    print(
        f"y_train dtype : {y_train.dtype}"
    )

    # ========================================================
    # LOAD VALIDATION
    # ========================================================

    print()
    print("=" * 70)
    print("CHARGEMENT VALIDATION")
    print("=" * 70)

    X_validation = load_numpy(
        X_VALIDATION_PATH
    )

    y_validation = load_numpy(
        Y_VALIDATION_PATH
    )

    print()
    print(
        f"X_validation : {X_validation.shape}"
    )

    print(
        f"y_validation : {y_validation.shape}"
    )

    print(
        f"X_validation dtype : "
        f"{X_validation.dtype}"
    )

    print(
        f"y_validation dtype : "
        f"{y_validation.dtype}"
    )

    # ========================================================
    # VALIDATE DATA
    # ========================================================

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
    print("=" * 70)
    print("✓ TOUS LES DATASETS SONT VALIDES")
    print("=" * 70)

    # ========================================================
    # FEATURE NAMES
    # ========================================================

    feature_names = load_feature_names()

    # ========================================================
    # PRINT FEATURES
    # ========================================================

    print()
    print("=" * 70)
    print("FEATURES")
    print("=" * 70)

    print(
        f"Nombre de features : "
        f"{len(feature_names)}"
    )

    for i, feature in enumerate(feature_names):

        print(
            f"{i:03d} : {feature}"
        )

    # ========================================================
    # TARGET DIAGNOSTIC
    # ========================================================

    print_target_statistics(
        y_train,
        y_validation
    )

    # ========================================================
    # MODEL CONFIGURATION
    # ========================================================

    print()
    print("=" * 70)
    print("PARAMÈTRES LIGHTGBM")
    print("=" * 70)

    params = {

        "objective": "regression_l1",

        "n_estimators": 2000,

        "learning_rate": 0.03,

        "num_leaves": 15,

        "max_depth": 6,

        "min_child_samples": 15,

        "subsample": 0.8,

        "colsample_bytree": 0.8,

        "reg_alpha": 0.1,

        "reg_lambda": 1.0,

        "random_state": RANDOM_STATE,

        "n_jobs": -1,

        "verbosity": -1,
    }

    for key, value in params.items():

        print(
            f"{key:20s}: {value}"
        )

    # ========================================================
    # CREATE MODEL
    # ========================================================

    print()
    print("=" * 70)
    print("CRÉATION DU MODÈLE")
    print("=" * 70)

    model = LGBMRegressor(
        **params
    )

    print(
        "✓ Modèle LightGBM Regressor créé."
    )

    # ========================================================
    # TRAINING
    # ========================================================

    print()
    print("=" * 70)
    print("ENTRAÎNEMENT")
    print("=" * 70)

    print()
    print(
        f"TRAIN      : {X_train.shape}"
    )

    print(
        f"VALIDATION : {X_validation.shape}"
    )

    print()
    print(
        "Early stopping : 50 rounds"
    )

    print()
    print(
        "Entraînement sur TRAIN uniquement..."
    )

    model.fit(

        X_train,

        y_train,

        eval_set=[
            (
                X_validation,
                y_validation
            )
        ],

        eval_names=[
            "validation"
        ],

        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                verbose=True
            ),
            lgb.log_evaluation(
                period=50
            ),
        ],
    )

    print()
    print(
        "✓ Entraînement terminé."
    )

    # ========================================================
    # BEST ITERATION
    # ========================================================

    best_iteration = model.best_iteration_

    print(
        f"Best iteration : "
        f"{best_iteration}"
    )

    # ========================================================
    # VALIDATION PREDICTION
    # ========================================================

    print()
    print("=" * 70)
    print("PRÉDICTIONS VALIDATION")
    print("=" * 70)

    y_pred_validation = model.predict(
        X_validation,
        num_iteration=best_iteration
    )

    # --------------------------------------------------------
    # Safety: time cannot be negative
    # --------------------------------------------------------

    y_pred_validation = np.maximum(
        y_pred_validation,
        0
    )

    print(
        f"Nombre de prédictions : "
        f"{len(y_pred_validation)}"
    )

    print(
        f"Shape : "
        f"{y_pred_validation.shape}"
    )

    print()
    print(
        "Exemples de prédictions :"
    )

    for i in range(
        min(10, len(y_pred_validation))
    ):

        true_value = y_validation[i]

        pred_value = y_pred_validation[i]

        print(
            f"{i:03d} | "
            f"True = {true_value:.2f} sec "
            f"({seconds_to_readable(true_value)}) | "
            f"Pred = {pred_value:.2f} sec "
            f"({seconds_to_readable(pred_value)})"
        )

    # ========================================================
    # VALIDATION METRICS
    # ========================================================

    validation_metrics = calculate_metrics(
        y_validation,
        y_pred_validation
    )

    print_metrics(
        validation_metrics,
        "VALIDATION"
    )

    # ========================================================
    # SAVE VALIDATION PREDICTIONS
    # ========================================================

    print()
    print("=" * 70)
    print("SAUVEGARDE PRÉDICTIONS")
    print("=" * 70)

    predictions_df = pd.DataFrame({

        "true_time_seconds":
            y_validation,

        "pred_time_seconds":
            y_pred_validation,

        "absolute_error_seconds":
            np.abs(
                y_validation
                - y_pred_validation
            ),

        "true_time_hours":
            y_validation / 3600.0,

        "pred_time_hours":
            y_pred_validation / 3600.0,

    })

    predictions_path = (
        PREDICTIONS_DIR
        / "validation_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False
    )

    print(
        f"✓ Prédictions sauvegardées :\n"
        f"{predictions_path}"
    )

    print(
        f"Shape : "
        f"{predictions_df.shape}"
    )

    # ========================================================
    # SAVE METRICS
    # ========================================================

    metrics_output = {

        "model": "LightGBMRegressor",

        "target": "y_time_seconds",

        "objective": "regression_l1",

        "dataset": "validation",

        "train_samples":
            int(X_train.shape[0]),

        "validation_samples":
            int(X_validation.shape[0]),

        "n_features":
            int(X_train.shape[1]),

        "best_iteration":
            int(best_iteration),

        "rules": {

            "augmentation": False,

            "smote": False,

            "scaling": False,

            "sequences": False,

            "test_used": False,

            "train_used_for_training": True,

            "validation_used_for_selection": True,
        },

        "metrics":
            validation_metrics,

        "target_statistics": {

            "train_min_seconds":
                float(np.min(y_train)),

            "train_max_seconds":
                float(np.max(y_train)),

            "train_mean_seconds":
                float(np.mean(y_train)),

            "train_median_seconds":
                float(np.median(y_train)),

            "validation_min_seconds":
                float(np.min(y_validation)),

            "validation_max_seconds":
                float(np.max(y_validation)),

            "validation_mean_seconds":
                float(np.mean(y_validation)),

            "validation_median_seconds":
                float(np.median(y_validation)),
        },

        "parameters":
            params,
    }

    metrics_path = (
        METRICS_DIR
        / "validation_metrics.json"
    )

    save_json(
        metrics_output,
        metrics_path
    )

    print(
        f"✓ Métriques sauvegardées :\n"
        f"{metrics_path}"
    )

    # ========================================================
    # CONFUSION MATRIX
    #
    # Not applicable to regression.
    # Instead save error summary.
    # ========================================================

    error_summary = pd.DataFrame({

        "metric": [

            "MAE_seconds",

            "RMSE_seconds",

            "Median_absolute_error_seconds",

            "R2",

            "MAPE_percent",

            "sMAPE_percent",
        ],

        "value": [

            validation_metrics[
                "mae_seconds"
            ],

            validation_metrics[
                "rmse_seconds"
            ],

            validation_metrics[
                "median_absolute_error_seconds"
            ],

            validation_metrics[
                "r2"
            ],

            validation_metrics[
                "mape_percent"
            ],

            validation_metrics[
                "smape_percent"
            ],
        ],
    })

    error_summary_path = (
        METRICS_DIR
        / "validation_error_summary.csv"
    )

    error_summary.to_csv(
        error_summary_path,
        index=False
    )

    print(
        f"✓ Résumé des erreurs sauvegardé :\n"
        f"{error_summary_path}"
    )

    # ========================================================
    # FEATURE IMPORTANCE
    # ========================================================

    print()
    print("=" * 70)
    print("FEATURE IMPORTANCE")
    print("=" * 70)

    importances = model.feature_importances_

    feature_importance_df = pd.DataFrame({

        "feature":
            feature_names,

        "importance":
            importances,
    })

    feature_importance_df = (
        feature_importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print(
        feature_importance_df.to_string(
            index=False
        )
    )

    feature_importance_path = (
        FEATURES_DIR
        / "feature_importance.csv"
    )

    feature_importance_df.to_csv(
        feature_importance_path,
        index=False
    )

    print()
    print(
        f"✓ Feature importance sauvegardée :\n"
        f"{feature_importance_path}"
    )

    # ========================================================
    # SAVE MODEL JOBLIB
    # ========================================================

    model_joblib_path = (
        MODEL_DIR
        / "time_to_next_event.joblib"
    )

    joblib.dump(
        model,
        model_joblib_path
    )

    print()
    print(
        f"✓ Modèle joblib sauvegardé :\n"
        f"{model_joblib_path}"
    )

    # ========================================================
    # SAVE NATIVE LIGHTGBM MODEL
    # ========================================================

    model_txt_path = (
        MODEL_DIR
        / "time_to_next_event.txt"
    )

    model.booster_.save_model(
        str(model_txt_path)
    )

    print(
        f"✓ Modèle LightGBM sauvegardé :\n"
        f"{model_txt_path}"
    )

    # ========================================================
    # SAVE PARAMETERS
    # ========================================================

    parameters_output = {

        "model":
            "LightGBMRegressor",

        "objective":
            "regression_l1",

        "best_iteration":
            int(best_iteration),

        "n_features":
            EXPECTED_FEATURES,

        "feature_names":
            feature_names,

        "parameters":
            params,

        "data_rules": {

            "augmentation":
                False,

            "smote":
                False,

            "scaling":
                False,

            "sequences":
                False,

            "test_used":
                False,
        },
    }

    parameters_path = (
        MODEL_DIR
        / "parameters.json"
    )

    save_json(
        parameters_output,
        parameters_path
    )

    print(
        f"✓ Paramètres sauvegardés :\n"
        f"{parameters_path}"
    )

    # ========================================================
    # SAVE FEATURE NAMES
    # ========================================================

    feature_names_output_path = (
        MODEL_DIR
        / "feature_names.txt"
    )

    with open(
        feature_names_output_path,
        "w",
        encoding="utf-8"
    ) as f:

        for feature in feature_names:

            f.write(
                feature + "\n"
            )

    print(
        f"✓ Feature names sauvegardés :\n"
        f"{feature_names_output_path}"
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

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

    print("VALIDATION METRICS")

    print(
        f"MAE              : "
        f"{validation_metrics['mae_seconds']:.2f} sec"
    )

    print(
        f"MAE              : "
        f"{validation_metrics['mae_hours']:.2f} h"
    )

    print(
        f"RMSE             : "
        f"{validation_metrics['rmse_seconds']:.2f} sec"
    )

    print(
        f"RMSE             : "
        f"{validation_metrics['rmse_hours']:.2f} h"
    )

    print(
        f"Median AE        : "
        f"{validation_metrics['median_absolute_error_seconds']:.2f} sec"
    )

    print(
        f"R²               : "
        f"{validation_metrics['r2']:.4f}"
    )

    print(
        f"Best iteration   : "
        f"{best_iteration}"
    )

    print()

    print("TEST")
    print("NON UTILISÉ À CETTE ÉTAPE")

    print()

    print("RÈGLES")
    print("✓ Aucune augmentation")
    print("✓ Aucun SMOTE")
    print("✓ Aucun scaling")
    print("✓ Pas de séquences")
    print("✓ TRAIN uniquement pour entraînement")
    print("✓ VALIDATION uniquement pour sélection")
    print("✓ TEST NON UTILISÉ")

    print()

    print("MODÈLE")
    print(model_joblib_path)

    print()

    print("PRÉDICTIONS VALIDATION")
    print(predictions_path)

    print()

    print("MÉTRIQUES VALIDATION")
    print(metrics_path)

    print()

    print("FEATURE IMPORTANCE")
    print(feature_importance_path)

    print()

    print("=" * 70)
    print("✓ LIGHTGBM REGRESSION TERMINÉ")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()