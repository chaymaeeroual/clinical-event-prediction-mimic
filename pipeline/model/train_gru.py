from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import joblib
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from gru_model import GRUMultiTask

# =================================================
# CONFIGURATION
# =================================================

SEQUENCE_DIR = Path("data/sequences")

ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "gru_model.pt"
TIME_SCALER_PATH = ARTIFACTS_DIR / "time_scaler.pkl"

HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 100
TIME_LOSS_WEIGHT = 1.0  # lambda pour équilibrer classification / régression

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =================================================
# DATASET
# =================================================

class SequenceDataset(Dataset):

    def __init__(self, X, y_event, y_time):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_event = torch.tensor(y_event, dtype=torch.long)
        self.y_time = torch.tensor(y_time, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y_event[idx], self.y_time[idx]


# =================================================
# LOAD DATA
# =================================================

def load_split(name):
    X = np.load(SEQUENCE_DIR / "X" / f"X_{name}.npy")
    y_event = np.load(SEQUENCE_DIR / "y_event" / f"y_event_{name}.npy")
    y_time = np.load(SEQUENCE_DIR / "y_time" / f"y_time_{name}.npy")
    return X, y_event, y_time


# =================================================
# TRAIN
# =================================================

def train():

    print("=" * 70)
    print("ENTRAÎNEMENT GRU MULTI-TÂCHES")
    print("=" * 70)

    X_train, y_event_train, y_time_train = load_split("train")
    X_val, y_event_val, y_time_val = load_split("validation")

    print(f"Train : X={X_train.shape} y_event={y_event_train.shape} y_time={y_time_train.shape}")
    print(f"Val   : X={X_val.shape} y_event={y_event_val.shape} y_time={y_time_val.shape}")

    num_event_classes = int(max(y_event_train.max(), y_event_val.max())) + 1
    input_dim = X_train.shape[-1]

    print(f"\nNombre de classes événement : {num_event_classes}")
    print(f"Nombre de features          : {input_dim}")

    # ---------------------------------------
    # Scaling des FEATURES X -- fit sur TRAIN uniquement
    # ---------------------------------------
    # CRITIQUE : sequence_builder ne scale rien volontairement
    # (voir en-tête du fichier : "Aucun scaling"). FEATURE_COLUMNS
    # contient des timestamps epoch bruts (prescription_starttime,
    # lab_time, hcpcs_time, clinical_event_time, de l'ordre de 1e9)
    # mélangés à des flags 0/1 et des compteurs 0-20. Sans ce scaling,
    # ces colonnes écrasent tout le reste du signal dans le GRU.

    n_train, seq_len, n_features = X_train.shape
    n_val = X_val.shape[0]

    feature_scaler = StandardScaler()

    X_train_flat = X_train.reshape(-1, n_features)
    X_train_flat_scaled = feature_scaler.fit_transform(X_train_flat)
    X_train = X_train_flat_scaled.reshape(n_train, seq_len, n_features)

    X_val_flat = X_val.reshape(-1, n_features)
    X_val_flat_scaled = feature_scaler.transform(X_val_flat)
    X_val = X_val_flat_scaled.reshape(n_val, seq_len, n_features)

    joblib.dump(feature_scaler, ARTIFACTS_DIR / "feature_scaler.pkl")
    print(f"Feature scaler sauvegardé : {ARTIFACTS_DIR / 'feature_scaler.pkl'}")

    print(f"\nX_train après scaling : min={X_train.min():.4f} max={X_train.max():.4f}")
    print(f"X_val après scaling   : min={X_val.min():.4f} max={X_val.max():.4f}")

    # ---------------------------------------
    # Scaling du temps -- fit sur TRAIN uniquement
    # ---------------------------------------

    time_scaler = StandardScaler()
    y_time_train_scaled = time_scaler.fit_transform(y_time_train.reshape(-1, 1)).flatten()
    y_time_val_scaled = time_scaler.transform(y_time_val.reshape(-1, 1)).flatten()

    joblib.dump(time_scaler, TIME_SCALER_PATH)
    print(f"\nTime scaler sauvegardé : {TIME_SCALER_PATH}")

    # ---------------------------------------
    # Pondération des classes (déséquilibre)
    # ---------------------------------------

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.arange(num_event_classes),
        y=y_event_train,
    )
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

    print(f"\nPoids de classes (déséquilibre) : {class_weights.cpu().numpy()}")

    # ---------------------------------------
    # DataLoaders
    # ---------------------------------------

    train_dataset = SequenceDataset(X_train, y_event_train, y_time_train_scaled)
    val_dataset = SequenceDataset(X_val, y_event_val, y_time_val_scaled)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ---------------------------------------
    # Modèle
    # ---------------------------------------

    model = GRUMultiTask(
        input_dim=input_dim,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        num_event_classes=num_event_classes,
        dropout=DROPOUT,
    ).to(DEVICE)

    event_criterion = nn.CrossEntropyLoss(weight=class_weights)
    time_criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for X_batch, y_event_batch, y_time_batch in train_loader:

            X_batch = X_batch.to(DEVICE)
            y_event_batch = y_event_batch.to(DEVICE)
            y_time_batch = y_time_batch.to(DEVICE)

            optimizer.zero_grad()

            event_logits, time_pred = model(X_batch)

            loss_event = event_criterion(event_logits, y_event_batch)
            loss_time = time_criterion(time_pred, y_time_batch)

            loss = loss_event + TIME_LOSS_WEIGHT * loss_time

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_batch.size(0)

        train_loss /= len(train_dataset)

        # ---------------------------------------
        # Validation
        # ---------------------------------------

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for X_batch, y_event_batch, y_time_batch in val_loader:

                X_batch = X_batch.to(DEVICE)
                y_event_batch = y_event_batch.to(DEVICE)
                y_time_batch = y_time_batch.to(DEVICE)

                event_logits, time_pred = model(X_batch)

                loss_event = event_criterion(event_logits, y_event_batch)
                loss_time = time_criterion(time_pred, y_time_batch)

                loss = loss_event + TIME_LOSS_WEIGHT * loss_time

                val_loss += loss.item() * X_batch.size(0)

        val_loss /= len(val_dataset)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{EPOCHS} | train_loss={train_loss:.4f} | val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_dim": input_dim,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "num_event_classes": num_event_classes,
                    "dropout": DROPOUT,
                },
                MODEL_PATH,
            )

    print(f"\nMeilleur val_loss : {best_val_loss:.4f}")
    print(f"Modèle sauvegardé : {MODEL_PATH}")


if __name__ == "__main__":
    train()