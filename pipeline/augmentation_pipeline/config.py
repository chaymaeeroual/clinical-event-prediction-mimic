from pathlib import Path
import torch


# ============================================================
# 1. DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_DIR = BASE_DIR / "models"

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. INPUT SEQUENCES
# ============================================================

# Séquences utilisées pour entraîner TimeGAN
TRAIN_SEQUENCE_PATH = ARTIFACTS_DIR / "train_sequences.npy"

# Masque de padding associé aux séquences
TRAIN_MASK_PATH = ARTIFACTS_DIR / "train_mask.npy"

# Longueurs réelles des séquences
TRAIN_LENGTH_PATH = ARTIFACTS_DIR / "train_lengths.npy"


# ============================================================
# 3. TIMEGAN MODEL
# ============================================================

TIMEGAN_MODEL_PATH = MODEL_DIR / "timegan.pt"


# ============================================================
# 4. GENERATED SYNTHETIC DATA
# ============================================================

# Séquences synthétiques générées par TimeGAN
SYNTHETIC_SEQUENCE_PATH = ARTIFACTS_DIR / "synthetic_sequences.npy"

# Masque / longueurs des séquences synthétiques
SYNTHETIC_MASK_PATH = ARTIFACTS_DIR / "synthetic_mask.npy"
SYNTHETIC_LENGTH_PATH = ARTIFACTS_DIR / "synthetic_lengths.npy"


# ============================================================
# 5. FEATURES
# ============================================================

# IMPORTANT :
# train_sequences.npy possède exactement 68 features.
#
# subject_id et hadm_id ne sont PAS inclus dans ces 68 features.
# Les 7 colonnes temporelles restent incluses dans les 68 features.
INPUT_DIM = 68


# ============================================================
# 6. TIMEGAN ARCHITECTURE
# ============================================================

LATENT_DIM = 24
HIDDEN_DIM = 64
NUM_LAYERS = 3
DROPOUT = 0.2


# ============================================================
# 7. TRAINING
# ============================================================

DEVICE = torch.device("cpu")

BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 500


# ============================================================
# 8. DATA AUGMENTATION
# ============================================================

# Exemple :
# AUGMENTATION_RATIO = 2
#
# Si le train contient 154 séquences :
# nombre synthétique cible ≈ 154 * 2 = 308
#
# Cette valeur pourra être ajustée plus tard selon
# l'évaluation des données synthétiques.
AUGMENTATION_RATIO = 2


# ============================================================
# 9. REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42