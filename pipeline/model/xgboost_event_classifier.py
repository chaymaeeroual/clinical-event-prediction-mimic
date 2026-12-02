

from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


################################################################################
# CONFIGURATION
################################################################################

SEED = 42

# -------------------------------------------------------------------------------
# Nombre de classes cliniques
# -------------------------------------------------------------------------------

N_CLASSES = 6

# -------------------------------------------------------------------------------
# Classes attendues
# -------------------------------------------------------------------------------

EXPECTED_CLASSES = np.arange(N_CLASSES)

# -------------------------------------------------------------------------------
# Early stopping
# -------------------------------------------------------------------------------

EARLY_STOPPING_ROUNDS = 50

# -------------------------------------------------------------------------------
# XGBoost
# -------------------------------------------------------------------------------

XGB_PARAMS = {
    "objective": "multi:softprob",
    "num_class": N_CLASSES,

    "n_estimators": 1000,

    "max_depth": 5,
    "learning_rate": 0.03,

    "subsample": 0.8,
    "colsample_bytree": 0.8,

    "min_child_weight": 3,
    "gamma": 0.0,

    "reg_alpha": 0.0,
    "reg_lambda": 1.0,

    "tree_method": "hist",

    "random_state": SEED,
    "n_jobs": -1,

    "eval_metric": "mlogloss",
}


################################################################################
# PATHS
################################################################################

# Script :
# C:\Users\ADMIN\Desktop\pfaproject\pipeline\model\
#
# parents[2] :
# C:\Users\ADMIN\Desktop\pfaproject\

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"

MODEL_READY_DIR = DATA_DIR / "model_ready"

XY_DIR = MODEL_READY_DIR / "x_y"

OUTPUT_DIR = MODEL_READY_DIR / "predictions"

MODEL_DIR = OUTPUT_DIR / "models"

METRICS_DIR = OUTPUT_DIR / "metrics"

PREDICTIONS_DIR = OUTPUT_DIR / "predictions"

FEATURES_DIR = OUTPUT_DIR / "features"


# Créer les dossiers

for directory in [
    OUTPUT_DIR,
    MODEL_DIR,
    METRICS_DIR,
    PREDICTIONS_DIR,
    FEATURES_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True
    )


################################################################################
# INPUT FILES
################################################################################

X_TRAIN_PATH = (
    XY_DIR
    / "X_train.npy"
)

Y_TRAIN_PATH = (
    XY_DIR
    / "y_event_train.npy"
)

X_VALIDATION_PATH = (
    XY_DIR
    / "X_validation.npy"
)

Y_VALIDATION_PATH = (
    XY_DIR
    / "y_event_validation.npy"
)

X_TEST_PATH = (
    XY_DIR
    / "X_test.npy"
)

Y_TEST_PATH = (
    XY_DIR
    / "y_event_test.npy"
)


################################################################################
# FEATURE NAMES
################################################################################

FEATURE_NAMES_PATH = (
    XY_DIR
    / "feature_names_train.txt"
)


################################################################################
# OUTPUT FILES
################################################################################

MODEL_PATH = (
    MODEL_DIR
    / "xgboost_next_event.json"
)

MODEL_JOBLIB_PATH = (
    MODEL_DIR
    / "xgboost_next_event.joblib"
)

VALIDATION_PRED_PATH = (
    PREDICTIONS_DIR
    / "xgboost_validation_predictions.csv"
)

TEST_PRED_PATH = (
    PREDICTIONS_DIR
    / "xgboost_test_predictions.csv"
)

VALIDATION_METRICS_PATH = (
    METRICS_DIR
    / "xgboost_validation_metrics.json"
)

TEST_METRICS_PATH = (
    METRICS_DIR
    / "xgboost_test_metrics.json"
)

CONFUSION_MATRIX_PATH = (
    METRICS_DIR
    / "xgboost_test_confusion_matrix.csv"
)

FEATURE_IMPORTANCE_PATH = (
    FEATURES_DIR
    / "xgboost_feature_importance.csv"
)


################################################################################
# PRINT HEADER
################################################################################

def print_header(title):

    print("\n")
    print("=" * 80)
    print(title)
    print("=" * 80)


################################################################################
# LOAD NPY
################################################################################

def load_numpy(path, name):

    print(f"\nChargement {name}")
    print(f"Path : {path}")

    if not path.exists():

        raise FileNotFoundError(
            f"\nFichier introuvable :\n{path}"
        )

    array = np.load(path)

    print(
        f"Shape : {array.shape}"
    )

    print(
        f"Dtype : {array.dtype}"
    )

    return array


################################################################################
# LOAD FEATURE NAMES
################################################################################

def load_feature_names():

    print_header(
        "LOAD FEATURE NAMES"
    )

    if not FEATURE_NAMES_PATH.exists():

        raise FileNotFoundError(
            f"\nFichier introuvable :\n"
            f"{FEATURE_NAMES_PATH}"
        )

    with open(
        FEATURE_NAMES_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        feature_names = [
            line.strip()
            for line in file
            if line.strip()
        ]

    print(
        f"Nombre de features : "
        f"{len(feature_names)}"
    )

    for index, feature in enumerate(
        feature_names
    ):

        print(
            f"{index:03d} : {feature}"
        )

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
    feature_names
):

    print_header(
        "VALIDATE DATA"
    )

    # ---------------------------------------------------------------------------
    # Dimensions X
    # ---------------------------------------------------------------------------

    if X_train.ndim != 2:

        raise ValueError(
            f"X_train doit être 2D : "
            f"{X_train.shape}"
        )

    if X_validation.ndim != 2:

        raise ValueError(
            f"X_validation doit être 2D : "
            f"{X_validation.shape}"
        )

    if X_test.ndim != 2:

        raise ValueError(
            f"X_test doit être 2D : "
            f"{X_test.shape}"
        )

    # ---------------------------------------------------------------------------
    # Dimensions y
    # ---------------------------------------------------------------------------

    if y_train.ndim != 1:

        raise ValueError(
            f"y_train doit être 1D : "
            f"{y_train.shape}"
        )

    if y_validation.ndim != 1:

        raise ValueError(
            f"y_validation doit être 1D : "
            f"{y_validation.shape}"
        )

    if y_test.ndim != 1:

        raise ValueError(
            f"y_test doit être 1D : "
            f"{y_test.shape}"
        )

    # ---------------------------------------------------------------------------
    # X / y
    # ---------------------------------------------------------------------------

    if len(X_train) != len(y_train):

        raise ValueError(
            "TRAIN : X et y n'ont pas "
            "le même nombre d'exemples."
        )

    if len(X_validation) != len(y_validation):

        raise ValueError(
            "VALIDATION : X et y n'ont pas "
            "le même nombre d'exemples."
        )

    if len(X_test) != len(y_test):

        raise ValueError(
            "TEST : X et y n'ont pas "
            "le même nombre d'exemples."
        )

    # ---------------------------------------------------------------------------
    # Même nombre de features
    # ---------------------------------------------------------------------------

    n_features = X_train.shape[1]

    if X_validation.shape[1] != n_features:

        raise ValueError(
            "TRAIN et VALIDATION n'ont pas "
            "le même nombre de features."
        )

    if X_test.shape[1] != n_features:

        raise ValueError(
            "TRAIN et TEST n'ont pas "
            "le même nombre de features."
        )

    if len(feature_names) != n_features:

        raise ValueError(
            f"Nombre de feature names = "
            f"{len(feature_names)}\n"
            f"Nombre de features X = "
            f"{n_features}"
        )

    # ---------------------------------------------------------------------------
    # NaN / Inf
    # ---------------------------------------------------------------------------

    for name, X in [
        ("TRAIN", X_train),
        ("VALIDATION", X_validation),
        ("TEST", X_test),
    ]:

        if not np.isfinite(X).all():

            raise ValueError(
                f"{name} contient NaN ou Inf."
            )

    # ---------------------------------------------------------------------------
    # Classes
    # ---------------------------------------------------------------------------

    for name, y in [
        ("TRAIN", y_train),
        ("VALIDATION", y_validation),
        ("TEST", y_test),
    ]:

        unique_classes = np.unique(y)

        print(
            f"\nClasses {name} : "
            f"{unique_classes}"
        )

        invalid_classes = [
            value
            for value in unique_classes
            if value not in EXPECTED_CLASSES
        ]

        if invalid_classes:

            raise ValueError(
                f"{name} contient des classes "
                f"invalides : {invalid_classes}"
            )

    # ---------------------------------------------------------------------------
    # Dtype cible
    # ---------------------------------------------------------------------------

    y_train = y_train.astype(np.int64)
    y_validation = y_validation.astype(np.int64)
    y_test = y_test.astype(np.int64)

    # ---------------------------------------------------------------------------
    # Résumé
    # ---------------------------------------------------------------------------

    print(
        "\n✓ X_train valide"
    )

    print(
        "✓ y_train valide"
    )

    print(
        "✓ X_validation valide"
    )

    print(
        "✓ y_validation valide"
    )

    print(
        "✓ X_test valide"
    )

    print(
        "✓ y_test valide"
    )

    print(
        f"\nNombre de features : "
        f"{n_features}"
    )

    return (
        y_train,
        y_validation,
        y_test
    )


################################################################################
# CLASS DISTRIBUTION
################################################################################

def print_class_distribution(
    y,
    dataset_name
):

    print_header(
        f"CLASS DISTRIBUTION - {dataset_name}"
    )

    counts = pd.Series(
        y
    ).value_counts(
        sort=False
    )

    for event_class in EXPECTED_CLASSES:

        count = int(
            counts.get(
                event_class,
                0
            )
        )

        percentage = (
            100.0 * count / len(y)
        )

        print(
            f"Event {event_class} : "
            f"{count:4d} "
            f"({percentage:6.2f} %)"
        )


################################################################################
# CREATE CLASS WEIGHTS
################################################################################

def compute_class_weights(y):

    print_header(
        "COMPUTE CLASS WEIGHTS"
    )

    counts = np.bincount(
        y,
        minlength=N_CLASSES
    )

    total = len(y)

    weights = np.zeros(
        N_CLASSES,
        dtype=np.float64
    )

    for class_id in range(
        N_CLASSES
    ):

        if counts[class_id] > 0:

            weights[class_id] = (
                total
                /
                (
                    N_CLASSES
                    *
                    counts[class_id]
                )
            )

        else:

            weights[class_id] = 0.0

    print(
        "Poids calculés uniquement "
        "à partir du TRAIN :"
    )

    for class_id in range(
        N_CLASSES
    ):

        print(
            f"Event {class_id} : "
            f"count={counts[class_id]} "
            f"weight={weights[class_id]:.6f}"
        )

    return weights


################################################################################
# BUILD SAMPLE WEIGHTS
################################################################################

def build_sample_weights(
    y,
    class_weights
):

    sample_weights = np.array(
        [
            class_weights[class_id]
            for class_id in y
        ],
        dtype=np.float64
    )

    return sample_weights


################################################################################
# BUILD MODEL
################################################################################

def build_model():

    print_header(
        "BUILD XGBOOST MODEL"
    )

    print(
        "Paramètres :"
    )

    for key, value in XGB_PARAMS.items():

        print(
            f"{key} : {value}"
        )

    model = XGBClassifier(
        **XGB_PARAMS
    )

    print(
        "\n✓ Modèle XGBoost créé."
    )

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
    class_weights
):

    print_header(
        "TRAIN XGBOOST"
    )

    sample_weights = build_sample_weights(
        y_train,
        class_weights
    )

    print(
        f"TRAIN : {X_train.shape}"
    )

    print(
        f"VALIDATION : {X_validation.shape}"
    )

    print(
        "\nEarly stopping : "
        f"{EARLY_STOPPING_ROUNDS} rounds"
    )

    print(
        "\nEntraînement..."
    )

    model.fit(
        X_train,
        y_train,

        sample_weight=sample_weights,

        eval_set=[
            (
                X_train,
                y_train
            ),
            (
                X_validation,
                y_validation
            )
        ],

        verbose=False
    )

    print(
        "\n✓ Entraînement terminé."
    )

    if hasattr(
        model,
        "best_iteration"
    ):

        print(
            f"Best iteration : "
            f"{model.best_iteration}"
        )

    if hasattr(
        model,
        "best_score"
    ):

        print(
            f"Best score : "
            f"{model.best_score}"
        )

    return model


################################################################################
# PREDICT
################################################################################

def predict(
    model,
    X,
    dataset_name
):

    print_header(
        f"PREDICTION - {dataset_name}"
    )

    probabilities = model.predict_proba(
        X
    )

    predictions = np.argmax(
        probabilities,
        axis=1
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


################################################################################
# COMPUTE METRICS
################################################################################

def compute_metrics(
    y_true,
    y_pred,
    dataset_name
):

    print_header(
        f"METRICS - {dataset_name}"
    )

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred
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

    metrics = {
        "dataset": dataset_name,
        "n_samples": int(len(y_true)),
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

    return metrics


################################################################################
# CLASSIFICATION REPORT
################################################################################

def print_classification_report(
    y_true,
    y_pred,
    dataset_name
):

    print_header(
        f"CLASSIFICATION REPORT - {dataset_name}"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES,
        zero_division=0
    )

    print(
        report
    )


################################################################################
# SAVE CONFUSION MATRIX
################################################################################

def save_confusion_matrix(
    y_true,
    y_pred
):

    print_header(
        "CONFUSION MATRIX"
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=EXPECTED_CLASSES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            f"true_event_{i}"
            for i in EXPECTED_CLASSES
        ],
        columns=[
            f"pred_event_{i}"
            for i in EXPECTED_CLASSES
        ]
    )

    matrix_df.to_csv(
        CONFUSION_MATRIX_PATH
    )

    print(
        matrix_df
    )

    print(
        f"\n✓ Matrice sauvegardée :\n"
        f"{CONFUSION_MATRIX_PATH}"
    )


################################################################################
# SAVE PREDICTIONS
################################################################################

def save_predictions(
    y_true,
    y_pred,
    probabilities,
    path
):

    print_header(
        f"SAVE PREDICTIONS - {path.name}"
    )

    data = {
        "y_true": y_true,
        "y_pred": y_pred,
    }

    for class_id in EXPECTED_CLASSES:

        data[
            f"prob_event_{class_id}"
        ] = probabilities[:, class_id]

    prediction_df = pd.DataFrame(
        data
    )

    prediction_df.to_csv(
        path,
        index=False
    )

    print(
        f"✓ Prédictions sauvegardées :\n"
        f"{path}"
    )

    print(
        f"Shape : {prediction_df.shape}"
    )


################################################################################
# SAVE METRICS
################################################################################

def save_metrics(
    metrics,
    path
):

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print(
        f"✓ Métriques sauvegardées :\n"
        f"{path}"
    )


################################################################################
# SAVE FEATURE IMPORTANCE
################################################################################

def save_feature_importance(
    model,
    feature_names
):

    print_header(
        "FEATURE IMPORTANCE"
    )

    importance = model.feature_importances_

    importance_df = pd.DataFrame(
        {
            "feature": feature_names,
            "importance": importance,
        }
    )

    importance_df = (
        importance_df
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )

    importance_df.to_csv(
        FEATURE_IMPORTANCE_PATH,
        index=False
    )

    print(
        importance_df.to_string(
            index=False
        )
    )

    print(
        f"\n✓ Feature importance sauvegardée :\n"
        f"{FEATURE_IMPORTANCE_PATH}"
    )


################################################################################
# SAVE MODEL
################################################################################

def save_model(model):

    print_header(
        "SAVE MODEL"
    )

    model.save_model(
        MODEL_PATH
    )

    print(
        f"✓ Modèle XGBoost sauvegardé :\n"
        f"{MODEL_PATH}"
    )

    # Sauvegarde joblib également

    joblib.dump(
        model,
        MODEL_JOBLIB_PATH
    )

    print(
        f"✓ Modèle joblib sauvegardé :\n"
        f"{MODEL_JOBLIB_PATH}"
    )


################################################################################
# MAIN
################################################################################

def main():

    print_header(
        "XGBOOST - NEXT CLINICAL EVENT CLASSIFICATION"
    )

    print(
        "\nOBJECTIF"
    )

    print(
        "Prédire le prochain événement clinique."
    )

    print(
        "\nTARGET"
    )

    print(
        "y_event = next_clinical_event"
    )

    print(
        "\nFEATURES"
    )

    print(
        "66 features"
    )

    print(
        "\nRÈGLES"
    )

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
        "✓ Pas d'entraînement sur validation/test"
    )

    print(
        "✓ Test utilisé uniquement pour l'évaluation finale"
    )


    ############################################################################
    # LOAD
    ############################################################################

    X_train = load_numpy(
        X_TRAIN_PATH,
        "X_train"
    )

    y_train = load_numpy(
        Y_TRAIN_PATH,
        "y_event_train"
    )

    X_validation = load_numpy(
        X_VALIDATION_PATH,
        "X_validation"
    )

    y_validation = load_numpy(
        Y_VALIDATION_PATH,
        "y_event_validation"
    )

    X_test = load_numpy(
        X_TEST_PATH,
        "X_test"
    )

    y_test = load_numpy(
        Y_TEST_PATH,
        "y_event_test"
    )


    ############################################################################
    # FEATURES
    ############################################################################

    feature_names = load_feature_names()


    ############################################################################
    # VALIDATE
    ############################################################################

    (
        y_train,
        y_validation,
        y_test
    ) = validate_data(
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        y_test,
        feature_names
    )


    ############################################################################
    # DISTRIBUTIONS
    ############################################################################

    print_class_distribution(
        y_train,
        "TRAIN"
    )

    print_class_distribution(
        y_validation,
        "VALIDATION"
    )

    print_class_distribution(
        y_test,
        "TEST"
    )


    ############################################################################
    # CLASS WEIGHTS
    ############################################################################

    class_weights = compute_class_weights(
        y_train
    )


    ############################################################################
    # BUILD MODEL
    ############################################################################

    model = build_model()


    ############################################################################
    # TRAIN
    ############################################################################

    model = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation,
        class_weights
    )


    ############################################################################
    # VALIDATION PREDICTION
    ############################################################################

    (
        validation_predictions,
        validation_probabilities
    ) = predict(
        model,
        X_validation,
        "VALIDATION"
    )


    ############################################################################
    # VALIDATION METRICS
    ############################################################################

    validation_metrics = compute_metrics(
        y_validation,
        validation_predictions,
        "VALIDATION"
    )

    print_classification_report(
        y_validation,
        validation_predictions,
        "VALIDATION"
    )


    ############################################################################
    # TEST PREDICTION
    ############################################################################

    (
        test_predictions,
        test_probabilities
    ) = predict(
        model,
        X_test,
        "TEST"
    )


    ############################################################################
    # TEST METRICS
    ############################################################################

    test_metrics = compute_metrics(
        y_test,
        test_predictions,
        "TEST"
    )

    print_classification_report(
        y_test,
        test_predictions,
        "TEST"
    )


    ############################################################################
    # CONFUSION MATRIX
    ############################################################################

    save_confusion_matrix(
        y_test,
        test_predictions
    )


    ############################################################################
    # SAVE PREDICTIONS
    ############################################################################

    save_predictions(
        y_validation,
        validation_predictions,
        validation_probabilities,
        VALIDATION_PRED_PATH
    )

    save_predictions(
        y_test,
        test_predictions,
        test_probabilities,
        TEST_PRED_PATH
    )


    ############################################################################
    # SAVE METRICS
    ############################################################################

    save_metrics(
        validation_metrics,
        VALIDATION_METRICS_PATH
    )

    save_metrics(
        test_metrics,
        TEST_METRICS_PATH
    )


    ############################################################################
    # FEATURE IMPORTANCE
    ############################################################################

    save_feature_importance(
        model,
        feature_names
    )


    ############################################################################
    # SAVE MODEL
    ############################################################################

    save_model(
        model
    )


    ############################################################################
    # FINAL SUMMARY
    ############################################################################

    print_header(
        "XGBOOST CLASSIFICATION TERMINÉE"
    )

    print(
        "\nTRAIN"
    )

    print(
        f"X : {X_train.shape}"
    )

    print(
        f"y : {y_train.shape}"
    )

    print(
        "\nVALIDATION"
    )

    print(
        f"X : {X_validation.shape}"
    )

    print(
        f"y : {y_validation.shape}"
    )

    print(
        f"Accuracy : "
        f"{validation_metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1 : "
        f"{validation_metrics['macro_f1']:.4f}"
    )

    print(
        "\nTEST"
    )

    print(
        f"X : {X_test.shape}"
    )

    print(
        f"y : {y_test.shape}"
    )

    print(
        f"Accuracy : "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Macro F1 : "
        f"{test_metrics['macro_f1']:.4f}"
    )

    print(
        "\nMODÈLE"
    )

    print(
        MODEL_PATH
    )

    print(
        "\nPRÉDICTIONS TEST"
    )

    print(
        TEST_PRED_PATH
    )

    print(
        "\nMÉTRIQUES TEST"
    )

    print(
        TEST_METRICS_PATH
    )

    print(
        "\nFEATURE IMPORTANCE"
    )

    print(
        FEATURE_IMPORTANCE_PATH
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "NEXT CLINICAL EVENT PREDICTION READY"
    )

    print(
        "=" * 80
    )


################################################################################
# RUN
################################################################################

if __name__ == "__main__":

    main()