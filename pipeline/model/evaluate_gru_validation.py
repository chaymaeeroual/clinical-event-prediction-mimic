from pathlib import Path

import numpy as np
import torch
import joblib

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
)

from gru_model import GRUMultiTask

# =================================================
# CONFIGURATION
# =================================================

SEQUENCE_DIR = Path("data/sequences")
ARTIFACTS_DIR = Path("artifacts")

MODEL_PATH = ARTIFACTS_DIR / "gru_model.pt"
TIME_SCALER_PATH = ARTIFACTS_DIR / "time_scaler.pkl"

DEVICE = torch.device("cpu")


def load_validation():
    X = np.load(SEQUENCE_DIR / "X" / "X_validation.npy")
    y_event = np.load(SEQUENCE_DIR / "y_event" / "y_event_validation.npy")
    y_time = np.load(SEQUENCE_DIR / "y_time" / "y_time_validation.npy")  # secondes brutes
    return X, y_event, y_time


def evaluate():

    print("#" * 70)
    print("GRU VALIDATION EVALUATION")
    print("#" * 70)
    print("\n⚠ Cette évaluation utilise UNIQUEMENT VALIDATION.")
    print("Le TEST n'est PAS chargé.\n")

    # ---------------------------------------
    # Chargement des données
    # ---------------------------------------

    X, y_event, y_time_seconds = load_validation()

    print(f"X       : {X.shape}")
    print(f"y_event : {y_event.shape}")
    print(f"y_time  : {y_time_seconds.shape}")

    # ---------------------------------------
    # Scaling des features X -- transform uniquement, avec le scaler
    # sauvegardé par train_gru.py (fit sur train, jamais refit ici)
    # ---------------------------------------

    feature_scaler = joblib.load(ARTIFACTS_DIR / "feature_scaler.pkl")

    n_val, seq_len, n_features = X.shape
    X_flat = X.reshape(-1, n_features)
    X_flat_scaled = feature_scaler.transform(X_flat)
    X = X_flat_scaled.reshape(n_val, seq_len, n_features)

    print(f"✓ Feature scaler chargé (transform uniquement) : {ARTIFACTS_DIR / 'feature_scaler.pkl'}")

    # ---------------------------------------
    # Chargement du modèle (checkpoint contient sa propre config)
    # ---------------------------------------

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)

    model = GRUMultiTask(
        input_dim=checkpoint["input_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_layers=checkpoint["num_layers"],
        num_event_classes=checkpoint["num_event_classes"],
        dropout=checkpoint["dropout"],
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"\n✓ Modèle chargé : {MODEL_PATH}")
    print(f"✓ Nombre de classes événement (entraînées) : {checkpoint['num_event_classes']}")

    # ---------------------------------------
    # Chargement du time scaler (transform / inverse_transform uniquement)
    # ---------------------------------------

    time_scaler = joblib.load(TIME_SCALER_PATH)
    print(f"✓ Time scaler chargé : {TIME_SCALER_PATH}")

    # ---------------------------------------
    # Prédiction
    # ---------------------------------------

    X_tensor = torch.tensor(X, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        event_logits, time_pred_scaled = model(X_tensor)

    event_pred = torch.argmax(event_logits, dim=1).cpu().numpy()

    # Retour à l'échelle réelle (secondes) -- inverse_transform uniquement
    time_pred_seconds = time_scaler.inverse_transform(
        time_pred_scaled.cpu().numpy().reshape(-1, 1)
    ).flatten()

    # Le temps ne peut pas être négatif -- clip après inverse_transform
    time_pred_seconds = np.clip(time_pred_seconds, a_min=0, a_max=None)

    # ---------------------------------------
    # ÉVÉNEMENT -- classification
    # ---------------------------------------

    print("\n" + "#" * 70)
    print("EVENT PREDICTION")
    print("#" * 70)

    accuracy = accuracy_score(y_event, event_pred)
    balanced_acc = balanced_accuracy_score(y_event, event_pred)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_event, event_pred, average="macro", zero_division=0
    )

    print(f"\nAccuracy          : {accuracy:.4f}")
    print(f"Balanced Accuracy : {balanced_acc:.4f}")
    print(f"Macro Precision   : {precision:.4f}")
    print(f"Macro Recall      : {recall:.4f}")
    print(f"Macro F1          : {f1:.4f}")

    # Classes réellement présentes dans validation (évite les lignes
    # "0.00" pour des classes inexistantes qui polluaient le rapport)
    present_labels = sorted(np.unique(np.concatenate([y_event, event_pred])).tolist())

    print("\n" + "=" * 70)
    print("CLASSIFICATION REPORT (classes présentes uniquement)")
    print("=" * 70)
    print(classification_report(y_event, event_pred, labels=present_labels, zero_division=0))

    print("=" * 70)
    print("CONFUSION MATRIX")
    print("=" * 70)
    print("Rows = REAL | Columns = PREDICTED")
    print(f"Labels : {present_labels}")
    print(confusion_matrix(y_event, event_pred, labels=present_labels))

    # ---------------------------------------
    # TEMPS -- régression (en secondes réelles, converties)
    # ---------------------------------------

    print("\n" + "#" * 70)
    print("TIME-TO-EVENT PREDICTION")
    print("#" * 70)

    mae_sec = mean_absolute_error(y_time_seconds, time_pred_seconds)
    rmse_sec = np.sqrt(mean_squared_error(y_time_seconds, time_pred_seconds))
    median_ae_sec = median_absolute_error(y_time_seconds, time_pred_seconds)

    print("\nMAE")
    print(f"  Secondes : {mae_sec:.2f}")
    print(f"  Heures   : {mae_sec / 3600:.4f}")
    print(f"  Jours    : {mae_sec / 86400:.4f}")

    print("\nRMSE")
    print(f"  Secondes : {rmse_sec:.2f}")
    print(f"  Heures   : {rmse_sec / 3600:.4f}")
    print(f"  Jours    : {rmse_sec / 86400:.4f}")

    print("\nMedian Absolute Error")
    print(f"  Secondes : {median_ae_sec:.2f}")
    print(f"  Heures   : {median_ae_sec / 3600:.4f}")
    print(f"  Jours    : {median_ae_sec / 86400:.4f}")

    # ---------------------------------------
    # Exemples
    # ---------------------------------------

    print("\n" + "#" * 70)
    print("EXEMPLES VALIDATION")
    print("#" * 70 + "\n")

    n_examples = min(15, len(y_event))
    for i in range(n_examples):
        correct = "✓" if y_event[i] == event_pred[i] else "✗"
        print(
            f"{i:03d} | Event réel={y_event[i]} | Event prédit={event_pred[i]} {correct} "
            f"| Temps réel={y_time_seconds[i]/3600:.2f} h | Temps prédit={time_pred_seconds[i]/3600:.2f} h"
        )

    # ---------------------------------------
    # Résumé final
    # ---------------------------------------

    print("\n" + "#" * 70)
    print("GRU VALIDATION - FINAL RESULTS")
    print("#" * 70)

    print("\nEVENT")
    print(f"Accuracy           : {accuracy:.4f}")
    print(f"Balanced Accuracy  : {balanced_acc:.4f}")
    print(f"Macro F1           : {f1:.4f}")

    print("\nTIME-TO-EVENT")
    print(f"MAE  : {mae_sec/3600:.4f} h ({mae_sec/86400:.4f} j)")
    print(f"RMSE : {rmse_sec/3600:.4f} h ({rmse_sec/86400:.4f} j)")

    print("\n" + "#" * 70)
    print("EVALUATION TERMINÉE")
    print("#" * 70)
    print("\n✓ Validation utilisée")
    print("✓ Test NON utilisé")
    print("✓ Aucun entraînement")
    print("✓ Aucun fit()")
    print("✓ Time scaler utilisé uniquement pour inverse_transform()")


if __name__ == "__main__":
    evaluate()