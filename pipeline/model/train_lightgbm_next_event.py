



from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from lightgbm import LGBMClassifier, early_stopping, log_evaluation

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
# CONFIGURATION
################################################################################

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

XY_DIR = (
    DATA_DIR
    / "model_ready"
    / "x_y"
)

PREDICTIONS_DIR = (
    DATA_DIR
    / "model_ready"
    / "predictions"
)

MODEL_DIR = (
    PREDICTIONS_DIR
    / "models"
    / "lightgbm_next_event"
)

PREDICTION_DIR = (
    PREDICTIONS_DIR
    / "predictions"
    / "lightgbm_next_event"
)

METRICS_DIR = (
    PREDICTIONS_DIR
    / "metrics"
    / "lightgbm_next_event"
)

FEATURE_DIR = (
    PREDICTIONS_DIR
    / "features"
    / "lightgbm_next_event"
)


################################################################################
# CREATE DIRECTORIES
################################################################################

MODEL_DIR.mkdir(parents=True, exist_ok=True)
PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


################################################################################
# FILES
################################################################################

X_TRAIN_PATH = XY_DIR / "X_train.npy"
Y_TRAIN_PATH = XY_DIR / "y_event_train.npy"

X_VALIDATION_PATH = XY_DIR / "X_validation.npy"
Y_VALIDATION_PATH = XY_DIR / "y_event_validation.npy"

X_TEST_PATH = XY_DIR / "X_test.npy"
Y_TEST_PATH = XY_DIR / "y_event_test.npy"

FEATURE_NAMES_PATH = XY_DIR / "feature_names_train.txt"


################################################################################
# CONSTANTS
################################################################################

EXPECTED_FEATURES = 66
NUM_CLASSES = 6
RANDOM_STATE = 42


################################################################################
# PRINT HEADER
################################################################################

def print_header(title):

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


################################################################################
# LOAD DATA
################################################################################

def load_data():

    print_header("LOAD DATA")

    X_train = np.load(X_TRAIN_PATH)
    y_train = np.load(Y_TRAIN_PATH)

    X_validation = np.load(X_VALIDATION_PATH)
    y_validation = np.load(Y_VALIDATION_PATH)

    X_test = np.load(X_TEST_PATH)
    y_test = np.load(Y_TEST_PATH)

    print(f"X_train       : {X_train.shape}")
    print(f"y_train       : {y_train.shape}")

    print(f"X_validation  : {X_validation.shape}")
    print(f"y_validation  : {y_validation.shape}")

    print(f"X_test        : {X_test.shape}")
    print(f"y_test        : {y_test.shape}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )


################################################################################
# LOAD FEATURE NAMES
################################################################################

def load_feature_names():

    print_header("LOAD FEATURE NAMES")

    if not FEATURE_NAMES_PATH.exists():

        raise FileNotFoundError(
            f"Fichier introuvable : {FEATURE_NAMES_PATH}"
        )

    feature_names = [
        line.strip()
        for line in FEATURE_NAMES_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    print(f"Nombre de features : {len(feature_names)}")

    if len(feature_names) != EXPECTED_FEATURES:

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{len(feature_names)} au lieu de {EXPECTED_FEATURES}"
        )

    for i, feature in enumerate(feature_names):

        print(f"{i:03d} : {feature}")

    return feature_names


################################################################################
# VALIDATE DATA
################################################################################

def validate_data(
    X_train,
    y_train,
    X_validation,
    y_validation,
    X_test,
    y_test,
):

    print_header("VALIDATION DES DONNÉES")

    datasets = {
        "TRAIN": (X_train, y_train),
        "VALIDATION": (X_validation, y_validation),
        "TEST": (X_test, y_test),
    }

    for name, (X, y) in datasets.items():

        print()
        print(name)

        print(f"X shape : {X.shape}")
        print(f"y shape : {y.shape}")

        if X.ndim != 2:
            raise ValueError(
                f"{name}: X doit être 2D."
            )

        if X.shape[1] != EXPECTED_FEATURES:
            raise ValueError(
                f"{name}: {X.shape[1]} features "
                f"au lieu de {EXPECTED_FEATURES}."
            )

        if len(X) != len(y):
            raise ValueError(
                f"{name}: X et y ont des tailles différentes."
            )

        if np.isnan(X).any():
            raise ValueError(
                f"{name}: NaN détectés dans X."
            )

        if np.isnan(y).any():
            raise ValueError(
                f"{name}: NaN détectés dans y."
            )

        print("✓ X valide")
        print("✓ y valide")

    print()
    print("Classes TRAIN :", np.unique(y_train))
    print("Classes VALIDATION :", np.unique(y_validation))
    print("Classes TEST :", np.unique(y_test))

    expected_classes = np.arange(NUM_CLASSES)

    if not np.array_equal(
        np.unique(y_train),
        expected_classes
    ):

        raise ValueError(
            "Les classes TRAIN ne correspondent pas à 0..5."
        )

    print("✓ Classes TRAIN valides")


################################################################################
# CLASS DISTRIBUTION
################################################################################

def print_distribution(y, name):

    print_header(f"DISTRIBUTION {name}")

    counts = np.bincount(
        y.astype(int),
        minlength=NUM_CLASSES
    )

    total = len(y)

    for event, count in enumerate(counts):

        percentage = (
            100.0 * count / total
            if total > 0
            else 0.0
        )

        print(
            f"Event {event} : "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


################################################################################
# COMPUTE CLASS WEIGHTS
################################################################################

def compute_train_weights(y_train):

    print_header("CLASS WEIGHTS - TRAIN UNIQUEMENT")

    classes = np.arange(NUM_CLASSES)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    class_weights = {
        int(cls): float(weight)
        for cls, weight in zip(
            classes,
            weights
        )
    }

    for cls in classes:

        count = int(
            np.sum(y_train == cls)
        )

        print(
            f"Event {cls} : "
            f"count={count} "
            f"weight={class_weights[cls]:.6f}"
        )

    return class_weights


################################################################################
# BUILD SAMPLE WEIGHTS
################################################################################

def build_sample_weights(
    y,
    class_weights
):

    return np.array(
        [
            class_weights[int(label)]
            for label in y
        ],
        dtype=np.float32
    )


################################################################################
# CREATE MODEL
################################################################################

def create_model():

    print_header("CREATE LIGHTGBM MODEL")

    model = LGBMClassifier(

        objective="multiclass",

        num_class=NUM_CLASSES,

        n_estimators=1000,

        learning_rate=0.03,

        num_leaves=15,

        max_depth=5,

        min_child_samples=20,

        subsample=0.8,

        colsample_bytree=0.8,

        reg_alpha=0.0,

        reg_lambda=1.0,

        random_state=RANDOM_STATE,

        n_jobs=-1,

        verbosity=-1,

    )

    print("Paramètres :")
    print("objective          : multiclass")
    print(f"num_class          : {NUM_CLASSES}")
    print("n_estimators       : 1000")
    print("learning_rate      : 0.03")
    print("num_leaves         : 15")
    print("max_depth          : 5")
    print("min_child_samples  : 20")
    print("subsample          : 0.8")
    print("colsample_bytree   : 0.8")
    print("reg_alpha          : 0.0")
    print("reg_lambda         : 1.0")
    print("random_state       : 42")
    print("n_jobs             : -1")

    print()
    print("✓ Modèle LightGBM créé.")

    return model


################################################################################
# TRAIN MODEL
################################################################################

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
    sample_weights
):

    print_header("TRAINING LIGHTGBM")

    print(f"TRAIN      : {X_train.shape}")
    print(f"VALIDATION : {X_validation.shape}")

    print()
    print("Early stopping : 50 rounds")
    print()
    print("Entraînement...")

    model.fit(

        X_train,
        y_train,

        sample_weight=sample_weights,

        eval_set=[
            (
                X_validation,
                y_validation
            )
        ],

        eval_metric="multi_logloss",

        callbacks=[

            early_stopping(
                stopping_rounds=50,
                verbose=True
            ),

            log_evaluation(
                period=50
            ),

        ],
    )

    print()
    print("✓ Entraînement terminé.")

    if hasattr(model, "best_iteration_"):

        print(
            f"Best iteration : "
            f"{model.best_iteration_}"
        )

    return model


################################################################################
# EVALUATION
################################################################################

def evaluate_model(
    model,
    X,
    y,
    dataset_name
):

    print_header(
        f"EVALUATION - {dataset_name}"
    )

    probabilities = model.predict_proba(X)

    predictions = np.argmax(
        probabilities,
        axis=1
    )

    accuracy = accuracy_score(
        y,
        predictions
    )

    balanced_accuracy = balanced_accuracy_score(
        y,
        predictions
    )

    macro_precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0
    )

    print()
    print(f"Nombre de prédictions : {len(predictions)}")
    print(
        f"Shape probabilities : "
        f"{probabilities.shape}"
    )

    print()
    print(f"Accuracy           : {accuracy:.4f}")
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
        y,
        predictions,
        labels=np.arange(NUM_CLASSES),
        zero_division=0
    )

    print(report)

    return {
        "dataset": dataset_name,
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
        "classification_report": classification_report(
            y,
            predictions,
            labels=np.arange(NUM_CLASSES),
            output_dict=True,
            zero_division=0
        ),
    }, predictions, probabilities


################################################################################
# CONFUSION MATRIX
################################################################################

def save_confusion_matrix(
    y_true,
    y_pred,
    dataset_name
):

    print_header(
        f"CONFUSION MATRIX - {dataset_name}"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES)
    )

    columns = [
        f"pred_event_{i}"
        for i in range(NUM_CLASSES)
    ]

    index = [
        f"true_event_{i}"
        for i in range(NUM_CLASSES)
    ]

    cm_df = pd.DataFrame(
        cm,
        index=index,
        columns=columns
    )

    print()
    print(cm_df)

    output_path = (
        METRICS_DIR
        / f"{dataset_name.lower()}_confusion_matrix.csv"
    )

    cm_df.to_csv(output_path)

    print()
    print(
        f"✓ Matrice sauvegardée : "
        f"{output_path}"
    )

    return cm_df


################################################################################
# SAVE PREDICTIONS
################################################################################

def save_predictions(
    y_true,
    y_pred,
    probabilities,
    dataset_name
):

    print_header(
        f"SAVE PREDICTIONS - {dataset_name}"
    )

    data = {

        "true_event": y_true,

        "predicted_event": y_pred,
    }

    for i in range(NUM_CLASSES):

        data[
            f"prob_event_{i}"
        ] = probabilities[:, i]

    df = pd.DataFrame(data)

    output_path = (
        PREDICTION_DIR
        / f"{dataset_name.lower()}_predictions.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"✓ Prédictions sauvegardées : "
        f"{output_path}"
    )

    print(
        f"Shape : {df.shape}"
    )

    return df


################################################################################
# SAVE METRICS
################################################################################

def save_metrics(
    metrics,
    dataset_name
):

    output_path = (
        METRICS_DIR
        / f"{dataset_name.lower()}_metrics.json"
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

    print(
        f"✓ Métriques sauvegardées : "
        f"{output_path}"
    )


################################################################################
# FEATURE IMPORTANCE
################################################################################

def save_feature_importance(
    model,
    feature_names
):

    print_header("FEATURE IMPORTANCE")

    importance = model.feature_importances_

    feature_df = pd.DataFrame({

        "feature": feature_names,

        "importance": importance,

    })

    feature_df = feature_df.sort_values(
        by="importance",
        ascending=False
    )

    print()
    print(feature_df.to_string(index=False))

    output_path = (
        FEATURE_DIR
        / "feature_importance.csv"
    )

    feature_df.to_csv(
        output_path,
        index=False
    )

    print()
    print(
        f"✓ Feature importance sauvegardée : "
        f"{output_path}"
    )

    return feature_df


################################################################################
# SAVE MODEL
################################################################################

def save_model(model):

    print_header("SAVE MODEL")

    joblib_path = (
        MODEL_DIR
        / "next_event.joblib"
    )

    booster_path = (
        MODEL_DIR
        / "next_event.txt"
    )

    joblib.dump(
        model,
        joblib_path
    )

    model.booster_.save_model(
        str(booster_path)
    )

    print(
        f"✓ Modèle joblib sauvegardé : "
        f"{joblib_path}"
    )

    print(
        f"✓ Modèle LightGBM sauvegardé : "
        f"{booster_path}"
    )


################################################################################
# SAVE CLASS WEIGHTS
################################################################################

def save_class_weights(
    class_weights
):

    output_path = (
        METRICS_DIR
        / "class_weights_train.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            class_weights,
            f,
            indent=4
        )

    print(
        f"✓ Poids sauvegardés : "
        f"{output_path}"
    )


################################################################################
# COMPARE VALIDATION / TEST
################################################################################

def print_final_summary(
    validation_metrics,
    test_metrics,
    model
):

    print_header(
        "FINAL SUMMARY - LIGHTGBM"
    )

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

    if hasattr(model, "best_iteration_"):

        print()
        print(
            f"Best iteration : "
            f"{model.best_iteration_}"
        )

    print()
    print("MODÈLE")
    print(
        MODEL_DIR
        / "next_event.joblib"
    )

    print()
    print("PRÉDICTIONS TEST")
    print(
        PREDICTION_DIR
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
# MAIN
################################################################################

def main():

    print_header(
        "LIGHTGBM - NEXT CLINICAL EVENT PREDICTION"
    )

    print()
    print("OBJECTIF")
    print("--------")
    print("Prédire le prochain événement clinique.")

    print()
    print("TARGET")
    print("------")
    print("y_event = next_clinical_event")

    print()
    print("RÈGLES")
    print("------")
    print("✓ Aucune augmentation")
    print("✓ Aucun SMOTE")
    print("✓ Aucun scaling")
    print("✓ Pas de séquences")
    print("✓ TRAIN uniquement pour l'entraînement")
    print("✓ VALIDATION uniquement pour early stopping")
    print("✓ TEST uniquement pour l'évaluation finale")

    # -------------------------------------------------------------------------
    # LOAD
    # -------------------------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    ) = load_data()

    # -------------------------------------------------------------------------
    # FEATURES
    # -------------------------------------------------------------------------

    feature_names = load_feature_names()

    # -------------------------------------------------------------------------
    # VALIDATION
    # -------------------------------------------------------------------------

    validate_data(
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
    )

    # -------------------------------------------------------------------------
    # DISTRIBUTIONS
    # -------------------------------------------------------------------------

    print_distribution(
        y_train,
        "TRAIN"
    )

    print_distribution(
        y_validation,
        "VALIDATION"
    )

    print_distribution(
        y_test,
        "TEST"
    )

    # -------------------------------------------------------------------------
    # CLASS WEIGHTS
    # -------------------------------------------------------------------------

    class_weights = compute_train_weights(
        y_train
    )

    save_class_weights(
        class_weights
    )

    # -------------------------------------------------------------------------
    # SAMPLE WEIGHTS
    # -------------------------------------------------------------------------

    sample_weights = build_sample_weights(
        y_train,
        class_weights
    )

    # -------------------------------------------------------------------------
    # MODEL
    # -------------------------------------------------------------------------

    model = create_model()

    # -------------------------------------------------------------------------
    # TRAIN
    # -------------------------------------------------------------------------

    model = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        sample_weights
    )

    # -------------------------------------------------------------------------
    # VALIDATION
    # -------------------------------------------------------------------------

    validation_metrics, validation_pred, validation_prob = evaluate_model(
        model,
        X_validation,
        y_validation,
        "VALIDATION"
    )

    save_predictions(
        y_validation,
        validation_pred,
        validation_prob,
        "VALIDATION"
    )

    save_metrics(
        validation_metrics,
        "VALIDATION"
    )

    save_confusion_matrix(
        y_validation,
        validation_pred,
        "VALIDATION"
    )

    # -------------------------------------------------------------------------
    # TEST
    # -------------------------------------------------------------------------

    test_metrics, test_pred, test_prob = evaluate_model(
        model,
        X_test,
        y_test,
        "TEST"
    )

    save_predictions(
        y_test,
        test_pred,
        test_prob,
        "TEST"
    )

    save_metrics(
        test_metrics,
        "TEST"
    )

    save_confusion_matrix(
        y_test,
        test_pred,
        "TEST"
    )

    # -------------------------------------------------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------------------------------------------------

    save_feature_importance(
        model,
        feature_names
    )

    # -------------------------------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------------------------------

    save_model(model)

    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------

    print_final_summary(
        validation_metrics,
        test_metrics,
        model
    )

    print()
    print("=" * 80)
    print("✓ LIGHTGBM NEXT EVENT TERMINÉ")
    print("=" * 80)


################################################################################
# ENTRY POINT
################################################################################

if __name__ == "__main__":

    main()