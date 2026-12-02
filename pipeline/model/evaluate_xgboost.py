# ============================================================
# evaluate_xgboost_test.py
#
# XGBOOST TEST EVALUATION
#
# OBJECTIF :
#   1. Prédire le prochain événement clinique
#   2. Prédire le délai jusqu'au prochain événement
#
# EVENT :
#   XGBoost Classifier
#   Classification multi-classes
#
# TIME :
#   XGBoost Regressor
#   log1p(y_time) pendant l'entraînement
#   expm1(prediction) pour revenir aux secondes
#
# IMPORTANT :
#   - Même structure que train_xgboost.py
#   - 68 features
#   - séquence de longueur 5
#   - 340 features aplaties
#   - + 5 features mask
#   - total = 345
#   - aucun scaling
#   - temps = REGRESSION, PAS classification
# ============================================================

from pathlib import Path
import json
import random
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
)

from xgboost import XGBClassifier, XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

SEQUENCE_LENGTH = 5
N_FEATURES = 68
FLAT_FEATURES = SEQUENCE_LENGTH * N_FEATURES
MASK_FEATURES = SEQUENCE_LENGTH
FINAL_FEATURES = FLAT_FEATURES + MASK_FEATURES

N_EVENT_CLASSES = 6

# ------------------------------------------------------------
# BASE DIRECTORY
# ------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

SEQUENCE_DIR = DATA_DIR / "sequences"

ARTIFACT_DIR = BASE_DIR / "artifacts" / "xgboost"

MODEL_DIR = ARTIFACT_DIR / "models"

TEST_RESULT_DIR = ARTIFACT_DIR / "test"

# ------------------------------------------------------------
# TEST DATA
# ------------------------------------------------------------

X_TEST_PATH = (
    SEQUENCE_DIR
    / "X"
    / "X_test.npy"
)

Y_EVENT_TEST_PATH = (
    SEQUENCE_DIR
    / "y_event"
    / "y_event_test.npy"
)

Y_TIME_TEST_PATH = (
    SEQUENCE_DIR
    / "y_time"
    / "y_time_test.npy"
)

MASK_TEST_PATH = (
    SEQUENCE_DIR
    / "mask"
    / "mask_test.npy"
)

# ------------------------------------------------------------
# MODELS
#
# EXACTEMENT ceux produits par le nouveau train_xgboost.py
# ------------------------------------------------------------

EVENT_MODEL_PATH = (
    MODEL_DIR
    / "xgb_event.json"
)

TIME_MODEL_PATH = (
    MODEL_DIR
    / "xgb_time_regressor.json"
)

EVENT_CLASSES_PATH = (
    MODEL_DIR
    / "event_classes.npy"
)

# ------------------------------------------------------------
# OUTPUT
# ------------------------------------------------------------

PREDICTIONS_PATH = (
    TEST_RESULT_DIR
    / "predictions.npz"
)

RESULTS_PATH = (
    TEST_RESULT_DIR
    / "results.json"
)


# ============================================================
# TIME INTERVALS
# ============================================================

TIME_INTERVALS = {
    0: "<1h",
    1: "1h-6h",
    2: "6h-24h",
    3: "1j-3j",
    4: "3j-7j",
    5: "7j-30j",
    6: ">30j",
}


# ============================================================
# SEED
# ============================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(seed)

    except Exception:
        pass


# ============================================================
# PRINT HEADER
# ============================================================

def print_header():

    print("\n" + "#" * 70)

    print("XGBOOST TEST EVALUATION")

    print("#" * 70)

    print(
        "\nObjectif :"
    )

    print(
        "Prédire le prochain événement "
        "et le délai jusqu'au prochain événement."
    )

    print(
        f"\nInput features : {N_FEATURES}"
    )

    print(
        f"Sequence length : {SEQUENCE_LENGTH}"
    )

    print(
        f"Flattened features : {FLAT_FEATURES}"
    )

    print(
        f"Mask features : {MASK_FEATURES}"
    )

    print(
        f"Final input : {FINAL_FEATURES}"
    )

    print(
        f"Event classes : {N_EVENT_CLASSES}"
    )

    print(
        "Time model : XGBoost Regression"
    )

    print(
        "Time transformation : log1p / expm1"
    )

    print(
        f"✓ Seed : {SEED}"
    )


# ============================================================
# CHECK FILES
# ============================================================

def check_files():

    print(
        "\n" + "=" * 70
    )

    print(
        "CHECK FILES"
    )

    print(
        "=" * 70
    )

    files = {

        "X TEST":
            X_TEST_PATH,

        "Y EVENT TEST":
            Y_EVENT_TEST_PATH,

        "Y TIME TEST":
            Y_TIME_TEST_PATH,

        "MASK TEST":
            MASK_TEST_PATH,

        "EVENT MODEL":
            EVENT_MODEL_PATH,

        "TIME REGRESSOR":
            TIME_MODEL_PATH,

        "EVENT CLASSES":
            EVENT_CLASSES_PATH,
    }

    for name, path in files.items():

        if not path.exists():

            raise FileNotFoundError(
                f"\nFichier introuvable :\n"
                f"{path}\n\n"
                f"Fichier : {name}"
            )

        print(
            f"✓ {name} : {path}"
        )


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING TEST DATA"
    )

    print(
        "=" * 70
    )

    X = np.load(
        X_TEST_PATH
    )

    y_event = np.load(
        Y_EVENT_TEST_PATH
    )

    y_time = np.load(
        Y_TIME_TEST_PATH
    )

    mask = np.load(
        MASK_TEST_PATH
    )

    print(
        f"\nX        : {X.shape}"
    )

    print(
        f"y_event  : {y_event.shape}"
    )

    print(
        f"y_time   : {y_time.shape}"
    )

    print(
        f"mask     : {mask.shape}"
    )

    # --------------------------------------------------------
    # Check X
    # --------------------------------------------------------

    if X.ndim != 3:

        raise ValueError(
            f"X doit être 3D. Reçu : {X.shape}"
        )

    if X.shape[1] != SEQUENCE_LENGTH:

        raise ValueError(
            f"Sequence length incorrect : "
            f"{X.shape[1]}"
        )

    if X.shape[2] != N_FEATURES:

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{X.shape[2]}"
        )

    # --------------------------------------------------------
    # Check y_event
    # --------------------------------------------------------

    if y_event.ndim != 1:

        y_event = y_event.reshape(-1)

    # --------------------------------------------------------
    # Check y_time
    # --------------------------------------------------------

    if y_time.ndim != 1:

        y_time = y_time.reshape(-1)

    # --------------------------------------------------------
    # Check mask
    # --------------------------------------------------------

    if mask.shape != (
        X.shape[0],
        SEQUENCE_LENGTH
    ):

        raise ValueError(
            f"Mask incorrect : {mask.shape}"
        )

    # --------------------------------------------------------
    # Number samples
    # --------------------------------------------------------

    n = X.shape[0]

    if len(y_event) != n:

        raise ValueError(
            "X et y_event ont des tailles différentes."
        )

    if len(y_time) != n:

        raise ValueError(
            "X et y_time ont des tailles différentes."
        )

    # --------------------------------------------------------
    # Finite
    # --------------------------------------------------------

    if not np.isfinite(X).all():

        raise ValueError(
            "X contient NaN ou Inf."
        )

    if not np.isfinite(y_time).all():

        raise ValueError(
            "y_time contient NaN ou Inf."
        )

    # --------------------------------------------------------
    # Event distribution
    # --------------------------------------------------------

    print(
        "\nÉvénements présents :"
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
            f"Event {int(event)} : {int(count)}"
        )

    # --------------------------------------------------------
    # Time statistics
    # --------------------------------------------------------

    print(
        "\ny_time :"
    )

    print(
        f"Min  : {y_time.min():.2f} sec"
    )

    print(
        f"Max  : {y_time.max():.2f} sec"
    )

    print(
        f"Mean : {y_time.mean():.2f} sec"
    )

    print(
        f"Median : {np.median(y_time):.2f} sec"
    )

    print(
        "\nMask unique :"
    )

    print(
        np.unique(mask)
    )

    return (
        X,
        y_event,
        y_time,
        mask
    )


# ============================================================
# PREPARE XGBOOST INPUT
# ============================================================

def prepare_xgboost_input(
    X,
    mask
):

    print(
        "\n" + "=" * 70
    )

    print(
        "PREPARING XGBOOST INPUT"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Flatten sequence
    #
    # (N, 5, 68)
    #
    # ->
    #
    # (N, 340)
    # --------------------------------------------------------

    X_flat = X.reshape(
        X.shape[0],
        -1
    )

    print(
        f"\nX séquentiel : {X.shape}"
    )

    print(
        f"X aplati     : {X_flat.shape}"
    )

    # --------------------------------------------------------
    # Mask
    # --------------------------------------------------------

    mask_float = mask.astype(
        np.float32
    )

    print(
        f"Mask         : {mask_float.shape}"
    )

    # --------------------------------------------------------
    # Concatenate
    # --------------------------------------------------------

    X_final = np.concatenate(
        [
            X_flat,
            mask_float
        ],
        axis=1
    )

    print(
        f"X final      : {X_final.shape}"
    )

    # --------------------------------------------------------
    # Check
    # --------------------------------------------------------

    if X_final.shape[1] != FINAL_FEATURES:

        raise ValueError(
            f"Nombre final de features incorrect : "
            f"{X_final.shape[1]} "
            f"(attendu {FINAL_FEATURES})"
        )

    if not np.isfinite(X_final).all():

        raise ValueError(
            "X final contient NaN ou Inf."
        )

    return X_final


# ============================================================
# LOAD EVENT MODEL
# ============================================================

def load_event_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING EVENT MODEL"
    )

    print(
        "=" * 70
    )

    event_model = XGBClassifier()

    event_model.load_model(
        str(EVENT_MODEL_PATH)
    )

    print(
        f"\n✓ Event model chargé : "
        f"{EVENT_MODEL_PATH}"
    )

    return event_model


# ============================================================
# LOAD TIME MODEL
# ============================================================

def load_time_model():

    print(
        "\n" + "=" * 70
    )

    print(
        "LOADING TIME REGRESSOR"
    )

    print(
        "=" * 70
    )

    time_model = XGBRegressor()

    time_model.load_model(
        str(TIME_MODEL_PATH)
    )

    print(
        f"\n✓ Time regressor chargé : "
        f"{TIME_MODEL_PATH}"
    )

    print(
        "\n✓ Le temps est traité comme "
        "une régression continue."
    )

    print(
        "✓ Le modèle a été entraîné sur log1p(y_time)."
    )

    print(
        "✓ expm1 sera utilisé après prédiction."
    )

    return time_model


# ============================================================
# LOAD EVENT CLASSES
# ============================================================

def load_event_classes():

    classes = np.load(
        EVENT_CLASSES_PATH
    )

    classes = np.asarray(
        classes
    )

    print(
        "\nClasses EVENT du modèle :"
    )

    print(
        classes
    )

    return classes


# ============================================================
# PREDICT EVENT
# ============================================================

def predict_event(
    model,
    X_test,
    event_classes
):

    print(
        "\n" + "=" * 70
    )

    print(
        "EVENT PREDICTION"
    )

    print(
        "=" * 70
    )

    pred = model.predict(
        X_test
    )

    pred = np.asarray(
        pred
    ).reshape(-1)

    # --------------------------------------------------------
    # Convert model indices to real event labels
    # --------------------------------------------------------

    if (
        len(event_classes) > 0
        and np.max(pred) < len(event_classes)
    ):

        pred = event_classes[
            pred.astype(int)
        ]

    pred = pred.astype(
        int
    )

    print(
        f"\n✓ Predictions EVENT : {len(pred)}"
    )

    print(
        "\nDistribution prédictions :"
    )

    unique, counts = np.unique(
        pred,
        return_counts=True
    )

    for value, count in zip(
        unique,
        counts
    ):

        print(
            f"Event {value} : {count}"
        )

    return pred


# ============================================================
# EVENT EVALUATION
# ============================================================

def evaluate_event(
    y_true,
    y_pred
):

    print(
        "\n" + "#" * 70
    )

    print(
        "EVENT EVALUATION"
    )

    print(
        "#" * 70
    )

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
        f"\nAccuracy          : {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{balanced_accuracy:.4f}"
    )

    print(
        f"Macro F1          : {macro_f1:.4f}"
    )

    print(
        f"Weighted F1       : {weighted_f1:.4f}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    labels = np.arange(
        N_EVENT_CLASSES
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

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print(
        "Confusion Matrix :"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    print(
        cm
    )

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(
            weighted_f1
        ),
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# TIME PREDICTION
# ============================================================

def predict_time(
    model,
    X_test
):

    print(
        "\n" + "=" * 70
    )

    print(
        "TIME PREDICTION"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Model predicts log1p(y_time)
    # --------------------------------------------------------

    pred_log = model.predict(
        X_test
    )

    pred_log = np.asarray(
        pred_log,
        dtype=np.float64
    ).reshape(-1)

    # --------------------------------------------------------
    # Return to seconds
    #
    # y = expm1(log1p(y))
    # --------------------------------------------------------

    pred_time = np.expm1(
        pred_log
    )

    # --------------------------------------------------------
    # No negative delays
    # --------------------------------------------------------

    pred_time = np.maximum(
        pred_time,
        0.0
    )

    print(
        f"\n✓ Predictions TIME : "
        f"{len(pred_time)}"
    )

    print(
        f"Prediction min : "
        f"{pred_time.min():.2f} sec"
    )

    print(
        f"Prediction max : "
        f"{pred_time.max():.2f} sec"
    )

    print(
        f"Prediction mean : "
        f"{pred_time.mean():.2f} sec"
    )

    return pred_time


# ============================================================
# TIME INTERVAL FROM SECONDS
# ============================================================

def time_to_interval(
    seconds
):

    seconds = float(
        seconds
    )

    hour = 3600.0
    day = 24.0 * hour

    if seconds < hour:

        return 0

    elif seconds < 6 * hour:

        return 1

    elif seconds < 24 * hour:

        return 2

    elif seconds < 3 * day:

        return 3

    elif seconds < 7 * day:

        return 4

    elif seconds < 30 * day:

        return 5

    else:

        return 6


# ============================================================
# TIME EVALUATION
# ============================================================

def evaluate_time(
    y_true,
    y_pred
):

    print(
        "\n" + "#" * 70
    )

    print(
        "TIME REGRESSION EVALUATION"
    )

    print(
        "#" * 70
    )

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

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

    mae_hours = mae / 3600.0

    rmse_hours = rmse / 3600.0

    print(
        f"\nMAE  : {mae:.2f} sec"
    )

    print(
        f"MAE  : {mae_hours:.2f} heures"
    )

    print(
        f"RMSE : {rmse:.2f} sec"
    )

    print(
        f"RMSE : {rmse_hours:.2f} heures"
    )

    # --------------------------------------------------------
    # Real intervals
    # --------------------------------------------------------

    y_true_intervals = np.array(
        [
            time_to_interval(x)
            for x in y_true
        ],
        dtype=int
    )

    # --------------------------------------------------------
    # Predicted intervals
    #
    # IMPORTANT :
    # Ce n'est PAS le modèle qui classe le temps.
    #
    # On transforme uniquement la prédiction continue
    # en intervalle pour faciliter l'interprétation.
    # --------------------------------------------------------

    y_pred_intervals = np.array(
        [
            time_to_interval(x)
            for x in y_pred
        ],
        dtype=int
    )

    # --------------------------------------------------------
    # Interval accuracy
    # --------------------------------------------------------

    interval_accuracy = accuracy_score(
        y_true_intervals,
        y_pred_intervals
    )

    interval_balanced_accuracy = (
        balanced_accuracy_score(
            y_true_intervals,
            y_pred_intervals
        )
    )

    interval_macro_f1 = f1_score(
        y_true_intervals,
        y_pred_intervals,
        average="macro",
        zero_division=0
    )

    interval_weighted_f1 = f1_score(
        y_true_intervals,
        y_pred_intervals,
        average="weighted",
        zero_division=0
    )

    print(
        "\n" + "-" * 70
    )

    print(
        "TIME INTERVAL ANALYSIS"
    )

    print(
        "-" * 70
    )

    print(
        f"\nInterval Accuracy : "
        f"{interval_accuracy:.4f}"
    )

    print(
        f"Interval Balanced Accuracy : "
        f"{interval_balanced_accuracy:.4f}"
    )

    print(
        f"Interval Macro F1 : "
        f"{interval_macro_f1:.4f}"
    )

    print(
        f"Interval Weighted F1 : "
        f"{interval_weighted_f1:.4f}"
    )

    # --------------------------------------------------------
    # Distribution
    # --------------------------------------------------------

    print(
        "\nTime intervals TRUE :"
    )

    for interval_id, name in TIME_INTERVALS.items():

        count = int(
            np.sum(
                y_true_intervals
                == interval_id
            )
        )

        print(
            f"{interval_id} "
            f"({name}) : {count}"
        )

    print(
        "\nTime intervals PREDICTED :"
    )

    for interval_id, name in TIME_INTERVALS.items():

        count = int(
            np.sum(
                y_pred_intervals
                == interval_id
            )
        )

        print(
            f"{interval_id} "
            f"({name}) : {count}"
        )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    labels = np.arange(7)

    print(
        "\nClassification Report "
        "sur les intervalles dérivés :"
    )

    print(
        classification_report(
            y_true_intervals,
            y_pred_intervals,
            labels=labels,
            target_names=[
                TIME_INTERVALS[i]
                for i in labels
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Confusion matrix
    # --------------------------------------------------------

    print(
        "Confusion Matrix :"
    )

    cm = confusion_matrix(
        y_true_intervals,
        y_pred_intervals,
        labels=labels
    )

    print(
        cm
    )

    return {
        "mae_seconds": float(mae),
        "rmse_seconds": float(rmse),
        "mae_hours": float(mae_hours),
        "rmse_hours": float(rmse_hours),
        "interval_accuracy": float(
            interval_accuracy
        ),
        "interval_balanced_accuracy": float(
            interval_balanced_accuracy
        ),
        "interval_macro_f1": float(
            interval_macro_f1
        ),
        "interval_weighted_f1": float(
            interval_weighted_f1
        ),
        "interval_confusion_matrix": (
            cm.tolist()
        ),
    }, y_true_intervals, y_pred_intervals


# ============================================================
# COMBINED SCORE
# ============================================================

def calculate_combined_score(
    event_macro_f1,
    time_interval_macro_f1
):

    # --------------------------------------------------------
    # Les deux objectifs ont le même poids.
    # --------------------------------------------------------

    score = (
        0.5 * event_macro_f1
        +
        0.5 * time_interval_macro_f1
    )

    return float(
        score
    )


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(
    event_results,
    time_results,
    y_event,
    pred_event,
    y_time,
    pred_time,
    y_true_time_intervals,
    y_pred_time_intervals,
    combined_score
):

    TEST_RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    np.savez(
        PREDICTIONS_PATH,

        y_event=y_event,

        pred_event=pred_event,

        y_time=y_time,

        pred_time=pred_time,

        y_time_interval=(
            y_true_time_intervals
        ),

        pred_time_interval=(
            y_pred_time_intervals
        )
    )

    # --------------------------------------------------------
    # Results JSON
    # --------------------------------------------------------

    results = {

        "model": "XGBoost",

        "objective":
            "next_event_and_time_to_event",

        "sequence_length":
            SEQUENCE_LENGTH,

        "input_features":
            N_FEATURES,

        "flattened_features":
            FLAT_FEATURES,

        "mask_features":
            MASK_FEATURES,

        "final_features":
            FINAL_FEATURES,

        "event_model":
            str(EVENT_MODEL_PATH),

        "time_model":
            str(TIME_MODEL_PATH),

        "event": event_results,

        "time": time_results,

        "combined_score":
            combined_score,
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print(
        "\n✓ Predictions sauvegardées :"
    )

    print(
        PREDICTIONS_PATH
    )

    print(
        "\n✓ Results sauvegardés :"
    )

    print(
        RESULTS_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore"
    )

    print_header()

    set_seed(
        SEED
    )

    print(
        "\n✓ Seed configuré"
    )

    # ========================================================
    # CHECK FILES
    # ========================================================

    check_files()

    # ========================================================
    # LOAD TEST
    # ========================================================

    (
        X,
        y_event,
        y_time,
        mask
    ) = load_test_data()

    # ========================================================
    # PREPARE XGBOOST
    # ========================================================

    X_test = prepare_xgboost_input(
        X=X,
        mask=mask
    )

    # ========================================================
    # LOAD MODELS
    # ========================================================

    event_model = load_event_model()

    time_model = load_time_model()

    event_classes = load_event_classes()

    # ========================================================
    # EVENT PREDICTION
    # ========================================================

    pred_event = predict_event(
        model=event_model,
        X_test=X_test,
        event_classes=event_classes
    )

    # ========================================================
    # EVENT EVALUATION
    # ========================================================

    event_results = evaluate_event(
        y_true=y_event.astype(int),
        y_pred=pred_event
    )

    # ========================================================
    # TIME PREDICTION
    # ========================================================

    pred_time = predict_time(
        model=time_model,
        X_test=X_test
    )

    # ========================================================
    # TIME EVALUATION
    # ========================================================

    (
        time_results,
        y_true_time_intervals,
        y_pred_time_intervals
    ) = evaluate_time(
        y_true=y_time.astype(float),
        y_pred=pred_time
    )

    # ========================================================
    # COMBINED SCORE
    # ========================================================

    combined_score = calculate_combined_score(
        event_macro_f1=event_results[
            "macro_f1"
        ],
        time_interval_macro_f1=time_results[
            "interval_macro_f1"
        ]
    )

    print(
        "\n" + "#" * 70
    )

    print(
        "COMBINED SCORE"
    )

    print(
        "#" * 70
    )

    print(
        f"\nEvent Macro F1 : "
        f"{event_results['macro_f1']:.4f}"
    )

    print(
        f"Time Interval Macro F1 : "
        f"{time_results['interval_macro_f1']:.4f}"
    )

    print(
        f"\nCombined score : "
        f"{combined_score:.4f}"
    )

    # ========================================================
    # SAVE
    # ========================================================

    save_results(
        event_results=event_results,

        time_results=time_results,

        y_event=y_event,

        pred_event=pred_event,

        y_time=y_time,

        pred_time=pred_time,

        y_true_time_intervals=(
            y_true_time_intervals
        ),

        y_pred_time_intervals=(
            y_pred_time_intervals
        ),

        combined_score=combined_score
    )

    # ========================================================
    # FINAL
    # ========================================================

    print(
        "\n" + "#" * 70
    )

    print(
        "XGBOOST TEST EVALUATION - FINAL"
    )

    print(
        "#" * 70
    )

    print(
        f"\nNombre de séquences TEST : "
        f"{len(y_event)}"
    )

    print(
        "\nEVENT"
    )

    print(
        f"Accuracy          : "
        f"{event_results['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{event_results['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{event_results['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1       : "
        f"{event_results['weighted_f1']:.4f}"
    )

    print(
        "\nTIME REGRESSION"
    )

    print(
        f"MAE               : "
        f"{time_results['mae_seconds']:.2f} sec"
    )

    print(
        f"MAE               : "
        f"{time_results['mae_hours']:.2f} heures"
    )

    print(
        f"RMSE              : "
        f"{time_results['rmse_seconds']:.2f} sec"
    )

    print(
        f"RMSE              : "
        f"{time_results['rmse_hours']:.2f} heures"
    )

    print(
        "\nTIME INTERVAL"
    )

    print(
        f"Accuracy          : "
        f"{time_results['interval_accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy : "
        f"{time_results['interval_balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1          : "
        f"{time_results['interval_macro_f1']:.4f}"
    )

    print(
        f"Weighted F1       : "
        f"{time_results['interval_weighted_f1']:.4f}"
    )

    print(
        "\nCOMBINED"
    )

    print(
        f"Score : {combined_score:.4f}"
    )

    print(
        "\n✓ Évaluation terminée."
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()