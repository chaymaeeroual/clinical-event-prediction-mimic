# ============================================================
# CATBOOST REGRESSOR - LOG TRANSFORM
# TIME TO NEXT CLINICAL EVENT
# ============================================================

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"C:\Users\ADMIN\Desktop\pfaproject")

INPUT_DIR = BASE_DIR / "data" / "model_ready" / "x_y"

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "model_ready"
    / "predictions"
    / "catboost_regression_log"
    / "time_to_next_event"
)

PREDICTIONS_DIR = OUTPUT_DIR / "predictions" / "validation"
METRICS_DIR = OUTPUT_DIR / "metrics" / "validation"
FEATURES_DIR = OUTPUT_DIR / "features"
MODEL_DIR = OUTPUT_DIR / "models"

for directory in [
    PREDICTIONS_DIR,
    METRICS_DIR,
    FEATURES_DIR,
    MODEL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# FILES
# ============================================================

X_TRAIN_PATH = INPUT_DIR / "X_train.npy"
Y_TRAIN_PATH = INPUT_DIR / "y_time_seconds_train.npy"

X_VAL_PATH = INPUT_DIR / "X_validation.npy"
Y_VAL_PATH = INPUT_DIR / "y_time_seconds_validation.npy"

FEATURE_NAMES_PATH = INPUT_DIR / "feature_names_train.txt"


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("CATBOOST REGRESSOR - LOG TRANSFORM")
print("TIME TO NEXT CLINICAL EVENT")
print("=" * 70)

print("""
OBJECTIF
--------
Prédire le temps jusqu'au prochain événement clinique.

STRATEGIE
---------
Régression sur log1p(y).

y_log = log1p(y_seconds)

Puis :
y_pred_seconds = expm1(y_pred_log)

RÈGLES
------
✓ Aucune augmentation
✓ Aucun SMOTE
✓ Aucun scaling
✓ Pas de séquences
✓ TRAIN uniquement pour entraînement
✓ VALIDATION uniquement pour sélection / early stopping
✓ TEST NON UTILISÉ
""")


# ============================================================
# CHARGEMENT TRAIN
# ============================================================

print("=" * 70)
print("CHARGEMENT TRAIN")
print("=" * 70)

X_train = np.load(X_TRAIN_PATH)
y_train = np.load(Y_TRAIN_PATH)

print("✓ X_train.npy")
print(f"  Path : {X_TRAIN_PATH}")

print("✓ y_time_seconds_train.npy")
print(f"  Path : {Y_TRAIN_PATH}")

print()
print(f"X_train : {X_train.shape}")
print(f"y_train : {y_train.shape}")
print(f"X_train dtype : {X_train.dtype}")
print(f"y_train dtype : {y_train.dtype}")


# ============================================================
# CHARGEMENT VALIDATION
# ============================================================

print()
print("=" * 70)
print("CHARGEMENT VALIDATION")
print("=" * 70)

X_validation = np.load(X_VAL_PATH)
y_validation = np.load(Y_VAL_PATH)

print("✓ X_validation.npy")
print(f"  Path : {X_VAL_PATH}")

print("✓ y_time_seconds_validation.npy")
print(f"  Path : {Y_VAL_PATH}")

print()
print(f"X_validation : {X_validation.shape}")
print(f"y_validation : {y_validation.shape}")
print(f"X_validation dtype : {X_validation.dtype}")
print(f"y_validation dtype : {y_validation.dtype}")


# ============================================================
# VALIDATION DES DATASETS
# ============================================================

def validate_dataset(X, y, name):

    print()
    print("-" * 70)
    print(name)
    print("-" * 70)

    print(f"X shape : {X.shape}")
    print(f"X dtype : {X.dtype}")

    print(f"y shape : {y.shape}")
    print(f"y dtype : {y.dtype}")

    if X.ndim != 2:
        raise ValueError(
            f"{name}: X doit être 2D."
        )

    if y.ndim != 1:
        raise ValueError(
            f"{name}: y doit être 1D."
        )

    if len(X) != len(y):
        raise ValueError(
            f"{name}: X et y n'ont pas le même nombre "
            f"d'échantillons."
        )

    if np.isnan(X).any():
        raise ValueError(
            f"{name}: X contient des NaN."
        )

    if np.isinf(X).any():
        raise ValueError(
            f"{name}: X contient des valeurs infinies."
        )

    if np.isnan(y).any():
        raise ValueError(
            f"{name}: y contient des NaN."
        )

    if np.isinf(y).any():
        raise ValueError(
            f"{name}: y contient des valeurs infinies."
        )

    if (y < 0).any():
        raise ValueError(
            f"{name}: y contient des temps négatifs."
        )

    print("✓ X valide")
    print("✓ y valide")
    print(f"✓ Nombre de features : {X.shape[1]}")
    print(f"✓ Nombre d'échantillons : {X.shape[0]}")
    print("✓ Aucun NaN")
    print("✓ Aucune valeur infinie")
    print("✓ Aucun temps négatif")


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


# ============================================================
# FEATURE NAMES
# ============================================================

print()
print("=" * 70)
print("CHARGEMENT DES FEATURE NAMES")
print("=" * 70)

if not FEATURE_NAMES_PATH.exists():
    raise FileNotFoundError(
        f"Feature names introuvable : {FEATURE_NAMES_PATH}"
    )

with open(
    FEATURE_NAMES_PATH,
    "r",
    encoding="utf-8"
) as f:

    feature_names = [
        line.strip()
        for line in f
        if line.strip()
    ]

print("✓ Fichier feature names trouvé :")
print(FEATURE_NAMES_PATH)

print(
    f"✓ Nombre de features : {len(feature_names)}"
)

if len(feature_names) != X_train.shape[1]:
    raise ValueError(
        f"Nombre de feature names ({len(feature_names)}) "
        f"!= nombre de features X ({X_train.shape[1]})"
    )

print()
print("=" * 70)
print("FEATURES")
print("=" * 70)

print(
    f"Nombre de features : {len(feature_names)}"
)

for i, feature in enumerate(feature_names):
    print(f"{i:03d} : {feature}")


# ============================================================
# DIAGNOSTIC CIBLE
# ============================================================

def print_target_diagnostics(y, name):

    print()
    print(name)
    print("-" * 70)

    q1 = np.percentile(y, 25)
    median = np.percentile(y, 50)
    q3 = np.percentile(y, 75)

    print(f"Nombre : {len(y)}")
    print(f"Minimum : {y.min():.2f} secondes")
    print(f"Maximum : {y.max():.2f} secondes")
    print(f"Moyenne : {y.mean():.2f} secondes")
    print(f"Médiane : {median:.2f} secondes")
    print(f"Écart-type : {y.std():.2f} secondes")
    print(f"Q1 : {q1:.2f} secondes")
    print(f"Q3 : {q3:.2f} secondes")
    print(f"Zeros : {(y == 0).sum()}")

    print()
    print("Après transformation log1p :")

    y_log = np.log1p(y)

    print(
        f"Minimum log : {y_log.min():.4f}"
    )

    print(
        f"Maximum log : {y_log.max():.4f}"
    )

    print(
        f"Moyenne log : {y_log.mean():.4f}"
    )

    print(
        f"Médiane log : {np.median(y_log):.4f}"
    )


print()
print("=" * 70)
print("DIAGNOSTIC DE LA CIBLE TEMPORELLE")
print("=" * 70)

print_target_diagnostics(
    y_train,
    "TRAIN"
)

print_target_diagnostics(
    y_validation,
    "VALIDATION"
)


# ============================================================
# TRANSFORMATION LOGARITHMIQUE
# ============================================================

print()
print("=" * 70)
print("TRANSFORMATION LOGARITHMIQUE")
print("=" * 70)

print("""
Transformation utilisée :

y_log = log1p(y_seconds)

Cette transformation réduit l'influence
des valeurs temporelles extrêmement grandes.
""")

y_train_log = np.log1p(y_train)
y_validation_log = np.log1p(y_validation)

print(
    f"✓ y_train_log shape : {y_train_log.shape}"
)

print(
    f"✓ y_validation_log shape : {y_validation_log.shape}"
)


# ============================================================
# PARAMETRES CATBOOST
# ============================================================

print()
print("=" * 70)
print("PARAMÈTRES CATBOOST")
print("=" * 70)

params = {
    "loss_function": "MAE",
    "eval_metric": "MAE",

    "iterations": 3000,
    "learning_rate": 0.03,

    "depth": 5,

    "l2_leaf_reg": 8,

    "random_seed": 42,

    "random_strength": 1.0,

    "bagging_temperature": 1.0,

    "od_type": "Iter",

    "od_wait": 75,

    "verbose": 100,

    "allow_writing_files": False
}

for key, value in params.items():
    print(f"{key:25s}: {value}")


# ============================================================
# CREATION MODELE
# ============================================================

print()
print("=" * 70)
print("CRÉATION DU MODÈLE")
print("=" * 70)

model = CatBoostRegressor(
    **params
)

print("✓ Modèle CatBoost Regressor créé.")


# ============================================================
# ENTRAINEMENT
# ============================================================

print()
print("=" * 70)
print("ENTRAÎNEMENT")
print("=" * 70)

print(
    f"TRAIN      : {X_train.shape}"
)

print(
    f"VALIDATION : {X_validation.shape}"
)

print()
print("Early stopping : 75 rounds")
print()
print("Entraînement sur TRAIN uniquement...")

model.fit(
    X_train,
    y_train_log,

    eval_set=(
        X_validation,
        y_validation_log
    ),

    use_best_model=True
)

print()
print("✓ Entraînement terminé.")

best_iteration = model.get_best_iteration()

print(
    f"Best iteration : {best_iteration}"
)


# ============================================================
# PREDICTIONS VALIDATION
# ============================================================

print()
print("=" * 70)
print("PRÉDICTIONS VALIDATION")
print("=" * 70)

y_pred_log = model.predict(
    X_validation
)

# Retour secondes
y_pred = np.expm1(
    y_pred_log
)

# Protection contre de très petites valeurs négatives
y_pred = np.maximum(
    y_pred,
    0
)

print(
    f"Nombre de prédictions : {len(y_pred)}"
)

print(
    f"Shape : {y_pred.shape}"
)


# ============================================================
# EXEMPLES
# ============================================================

def format_seconds(seconds):

    seconds = float(seconds)

    days = int(seconds // 86400)

    hours = int(
        (seconds % 86400) // 3600
    )

    minutes = int(
        (seconds % 3600) // 60
    )

    secs = int(
        seconds % 60
    )

    return (
        f"{days}j "
        f"{hours:02d}h "
        f"{minutes:02d}m "
        f"{secs:02d}s"
    )


print()
print("Exemples de prédictions")
print("-" * 90)

n_examples = min(
    10,
    len(y_validation)
)

for i in range(n_examples):

    true_value = y_validation[i]
    pred_value = y_pred[i]

    print(
        f"{i:03d} | "
        f"True = {true_value:.2f} sec "
        f"({format_seconds(true_value)}) | "
        f"Pred = {pred_value:.2f} sec "
        f"({format_seconds(pred_value)})"
    )


# ============================================================
# METRIQUES
# ============================================================

print()
print("=" * 70)
print("MÉTRIQUES VALIDATION")
print("=" * 70)

mae = mean_absolute_error(
    y_validation,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        y_pred
    )
)

median_ae = median_absolute_error(
    y_validation,
    y_pred
)

r2 = r2_score(
    y_validation,
    y_pred
)


# ------------------------------------------------------------
# MAPE
# ------------------------------------------------------------

non_zero_mask = (
    y_validation != 0
)

if non_zero_mask.sum() > 0:

    mape = np.mean(
        np.abs(
            (
                y_validation[non_zero_mask]
                -
                y_pred[non_zero_mask]
            )
            /
            y_validation[non_zero_mask]
        )
    ) * 100

else:

    mape = np.nan


# ------------------------------------------------------------
# sMAPE
# ------------------------------------------------------------

denominator = (
    np.abs(y_validation)
    +
    np.abs(y_pred)
)

valid_smape = (
    denominator != 0
)

if valid_smape.sum() > 0:

    smape = np.mean(
        2
        *
        np.abs(
            y_pred[valid_smape]
            -
            y_validation[valid_smape]
        )
        /
        denominator[valid_smape]
    ) * 100

else:

    smape = np.nan


print(
    f"MAE              : {mae:.2f} secondes"
)

print(
    f"MAE              : {mae / 3600:.2f} heures"
)

print(
    f"RMSE             : {rmse:.2f} secondes"
)

print(
    f"RMSE             : {rmse / 3600:.2f} heures"
)

print(
    f"Median AE        : {median_ae:.2f} secondes"
)

print(
    f"Median AE        : {median_ae / 3600:.2f} heures"
)

print(
    f"R²               : {r2:.4f}"
)

print(
    f"MAPE             : {mape:.2f} %"
)

print(
    f"sMAPE            : {smape:.2f} %"
)


# ============================================================
# EVALUATION PAR INTERVALLE
# ============================================================

print()
print("=" * 70)
print("ÉVALUATION PAR INTERVALLES TEMPORELS")
print("=" * 70)


# ------------------------------------------------------------
# Fonction intervalle
# ------------------------------------------------------------

def time_interval(seconds):

    hours = seconds / 3600

    if hours <= 6:
        return "0-6h"

    elif hours <= 24:
        return "6-24h"

    elif hours <= 48:
        return "1-2j"

    elif hours <= 168:
        return "2-7j"

    else:
        return ">7j"


# ------------------------------------------------------------
# Ordre des classes
# ------------------------------------------------------------

interval_order = {
    "0-6h": 0,
    "6-24h": 1,
    "1-2j": 2,
    "2-7j": 3,
    ">7j": 4
}


true_intervals = [
    time_interval(x)
    for x in y_validation
]

pred_intervals = [
    time_interval(x)
    for x in y_pred
]

true_classes = np.array([
    interval_order[x]
    for x in true_intervals
])

pred_classes = np.array([
    interval_order[x]
    for x in pred_intervals
])


# ------------------------------------------------------------
# Exact interval accuracy
# ------------------------------------------------------------

interval_accuracy = np.mean(
    true_classes == pred_classes
)


# ------------------------------------------------------------
# Accuracy ±1 interval
# ------------------------------------------------------------

interval_accuracy_tolerance = np.mean(
    np.abs(
        true_classes
        -
        pred_classes
    ) <= 1
)


print(
    f"Accuracy interval exacte : "
    f"{interval_accuracy * 100:.2f} %"
)

print(
    f"Accuracy avec tolérance ±1 intervalle : "
    f"{interval_accuracy_tolerance * 100:.2f} %"
)


# ============================================================
# DISTRIBUTION INTERVALLES
# ============================================================

print()
print("=" * 70)
print("DISTRIBUTION DES INTERVALLES")
print("=" * 70)

print()
print("VALIDATION - VRAI")
print("-" * 40)

true_distribution = pd.Series(
    true_intervals
).value_counts()

for interval_name in interval_order:

    count = true_distribution.get(
        interval_name,
        0
    )

    percentage = (
        count
        /
        len(true_intervals)
        *
        100
    )

    print(
        f"{interval_name:10s} : "
        f"{count:3d} "
        f"({percentage:6.2f} %)"
    )


print()
print("VALIDATION - PRÉDIT")
print("-" * 40)

pred_distribution = pd.Series(
    pred_intervals
).value_counts()

for interval_name in interval_order:

    count = pred_distribution.get(
        interval_name,
        0
    )

    percentage = (
        count
        /
        len(pred_intervals)
        *
        100
    )

    print(
        f"{interval_name:10s} : "
        f"{count:3d} "
        f"({percentage:6.2f} %)"
    )


# ============================================================
# RESUME ERREURS
# ============================================================

errors = (
    y_pred
    -
    y_validation
)

absolute_errors = np.abs(
    errors
)

error_summary = pd.DataFrame({

    "y_true_seconds":
        y_validation,

    "y_pred_seconds":
        y_pred,

    "absolute_error_seconds":
        absolute_errors,

    "absolute_error_hours":
        absolute_errors / 3600,

    "error_seconds":
        errors,

    "true_interval":
        true_intervals,

    "pred_interval":
        pred_intervals,

    "interval_distance":
        np.abs(
            true_classes
            -
            pred_classes
        )

})


# ============================================================
# SAUVEGARDE PREDICTIONS
# ============================================================

print()
print("=" * 70)
print("SAUVEGARDE PRÉDICTIONS")
print("=" * 70)

predictions_df = pd.DataFrame({

    "y_true_seconds":
        y_validation,

    "y_pred_seconds":
        y_pred,

    "absolute_error_seconds":
        absolute_errors,

    "true_interval":
        true_intervals,

    "pred_interval":
        pred_intervals

})

predictions_path = (
    PREDICTIONS_DIR
    /
    "validation_predictions.csv"
)

predictions_df.to_csv(
    predictions_path,
    index=False
)

print(
    "✓ Prédictions sauvegardées :"
)

print(predictions_path)

print(
    f"Shape : {predictions_df.shape}"
)


# ============================================================
# SAUVEGARDE METRIQUES
# ============================================================

metrics = {

    "model":
        "CatBoostRegressor_Log1p",

    "target":
        "y_time_seconds",

    "n_train":
        int(len(X_train)),

    "n_validation":
        int(len(X_validation)),

    "n_features":
        int(X_train.shape[1]),

    "best_iteration":
        int(best_iteration),

    "mae_seconds":
        float(mae),

    "mae_hours":
        float(mae / 3600),

    "rmse_seconds":
        float(rmse),

    "rmse_hours":
        float(rmse / 3600),

    "median_absolute_error_seconds":
        float(median_ae),

    "median_absolute_error_hours":
        float(median_ae / 3600),

    "r2":
        float(r2),

    "mape_percent":
        float(mape)
        if not np.isnan(mape)
        else None,

    "smape_percent":
        float(smape)
        if not np.isnan(smape)
        else None,

    "interval_accuracy":
        float(interval_accuracy),

    "interval_accuracy_percent":
        float(interval_accuracy * 100),

    "interval_accuracy_tolerance_plus_minus_1":
        float(interval_accuracy_tolerance),

    "interval_accuracy_tolerance_plus_minus_1_percent":
        float(
            interval_accuracy_tolerance
            *
            100
        ),

    "log_transform":
        "log1p",

    "inverse_transform":
        "expm1",

    "test_used":
        False,

    "augmentation":
        False,

    "smote":
        False,

    "scaling":
        False,

    "sequences":
        False

}

metrics_path = (
    METRICS_DIR
    /
    "validation_metrics.json"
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
    "✓ Métriques sauvegardées :"
)

print(metrics_path)


# ============================================================
# SAUVEGARDE RESUME ERREURS
# ============================================================

error_summary_path = (
    METRICS_DIR
    /
    "validation_error_summary.csv"
)

error_summary.to_csv(
    error_summary_path,
    index=False
)

print()
print(
    "✓ Résumé des erreurs sauvegardé :"
)

print(error_summary_path)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print()
print("=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

feature_importance = model.get_feature_importance()

feature_importance_df = pd.DataFrame({

    "feature":
        feature_names,

    "importance":
        feature_importance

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
    /
    "feature_importance.csv"
)

feature_importance_df.to_csv(
    feature_importance_path,
    index=False
)

print()
print(
    "✓ Feature importance sauvegardée :"
)

print(feature_importance_path)


# ============================================================
# SAUVEGARDE MODELE JOBLIB
# ============================================================

print()
print("=" * 70)
print("SAUVEGARDE DU MODÈLE")
print("=" * 70)

joblib_path = (
    MODEL_DIR
    /
    "time_to_next_event_log.joblib"
)

joblib.dump(
    model,
    joblib_path
)

print(
    "✓ Modèle joblib sauvegardé :"
)

print(joblib_path)


# ============================================================
# SAUVEGARDE MODELE CATBOOST
# ============================================================

catboost_path = (
    MODEL_DIR
    /
    "time_to_next_event_log.cbm"
)

model.save_model(
    catboost_path
)

print()
print(
    "✓ Modèle CatBoost sauvegardé :"
)

print(catboost_path)


# ============================================================
# SAUVEGARDE PARAMETRES
# ============================================================

parameters = {

    **params,

    "target":
        "y_time_seconds",

    "target_transformation":
        "log1p",

    "inverse_transformation":
        "expm1",

    "n_features":
        len(feature_names),

    "feature_names":
        feature_names

}

parameters_path = (
    MODEL_DIR
    /
    "parameters.json"
)

with open(
    parameters_path,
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
    "✓ Paramètres sauvegardés :"
)

print(parameters_path)


# ============================================================
# SAUVEGARDE FEATURE NAMES
# ============================================================

feature_names_output_path = (
    MODEL_DIR
    /
    "feature_names.txt"
)

with open(
    feature_names_output_path,
    "w",
    encoding="utf-8"
) as f:

    for feature in feature_names:
        f.write(
            feature
            +
            "\n"
        )

print()
print(
    "✓ Feature names sauvegardés :"
)

print(feature_names_output_path)


# ============================================================
# RESUME FINAL
# ============================================================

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
    f"{mae:.2f} sec"
)

print(
    f"MAE              : "
    f"{mae / 3600:.2f} h"
)

print(
    f"RMSE             : "
    f"{rmse:.2f} sec"
)

print(
    f"RMSE             : "
    f"{rmse / 3600:.2f} h"
)

print(
    f"Median AE        : "
    f"{median_ae:.2f} sec"
)

print(
    f"Median AE        : "
    f"{median_ae / 3600:.2f} h"
)

print(
    f"R²               : "
    f"{r2:.4f}"
)

print(
    f"Interval Accuracy : "
    f"{interval_accuracy * 100:.2f} %"
)

print(
    f"Accuracy ±1       : "
    f"{interval_accuracy_tolerance * 100:.2f} %"
)

print(
    f"Best iteration    : "
    f"{best_iteration}"
)

print()

print("TEST")
print(
    "NON UTILISÉ À CETTE ÉTAPE"
)

print()

print("RÈGLES")

print(
    "✓ Aucune augmentation"
)

print(
    "✓ Aucun SMOTE"
)

print(
    "✓ Aucun scaling"
)

print(
    "✓ Pas de séquences"
)

print(
    "✓ TRAIN uniquement pour entraînement"
)

print(
    "✓ VALIDATION uniquement pour sélection"
)

print(
    "✓ TEST NON UTILISÉ"
)

print()

print("MODÈLE")
print(joblib_path)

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
print("FIN")
print("=" * 70)