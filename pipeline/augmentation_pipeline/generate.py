
import os
from pathlib import Path

import numpy as np
import torch

from config import (
    DEVICE,
    LATENT_DIM,
    RANDOM_SEED
)

from timeGAN import TimeGAN


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_DIR = BASE_DIR / "checkpoints"

MODEL_PATH = MODEL_DIR / "timegan.pt"

TRAIN_SEQUENCE_PATH = (
    ARTIFACTS_DIR / "train_sequences.npy"
)

TRAIN_LENGTH_PATH = (
    ARTIFACTS_DIR / "train_lengths.npy"
)

OUTPUT_SEQUENCE_PATH = (
    ARTIFACTS_DIR / "synthetic_sequences.npy"
)

OUTPUT_LENGTH_PATH = (
    ARTIFACTS_DIR / "synthetic_lengths.npy"
)


# =========================================================
# GENERATION CONFIGURATION
# =========================================================

# Nombre de séquences synthétiques.
#
# Ici :
#
# 154 séquences réelles
# +
# 154 séquences synthétiques
# =
# 308 séquences au total
#
NUM_SYNTHETIC = 154


# =========================================================
# RANDOM SEED
# =========================================================

np.random.seed(
    RANDOM_SEED
)

torch.manual_seed(
    RANDOM_SEED
)


# =========================================================
# LOAD MODEL
# =========================================================

def load_model(
    feature_dim,
    model_path=MODEL_PATH
):

    print(
        "\n========== LOADING TIMEGAN =========="
    )

    # -----------------------------------------------------
    # Vérification modèle
    # -----------------------------------------------------

    if not model_path.exists():

        raise FileNotFoundError(
            "\nTimeGAN model not found:\n"
            f"{model_path}\n\n"
            "Le modèle doit être entraîné avec trainer.py "
            "avant la génération."
        )

    print(
        f"Model path : {model_path}"
    )

    # -----------------------------------------------------
    # Charger checkpoint
    # -----------------------------------------------------

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE
    )

    # -----------------------------------------------------
    # Vérification feature dimension
    # -----------------------------------------------------

    checkpoint_feature_dim = (
        checkpoint.get(
            "feature_dim",
            feature_dim
        )
    )

    if checkpoint_feature_dim != feature_dim:

        raise ValueError(
            "\nFeature dimension mismatch.\n"
            f"Checkpoint : {checkpoint_feature_dim}\n"
            f"Dataset    : {feature_dim}\n\n"
            "Le modèle et les séquences doivent "
            "utiliser exactement le même nombre "
            "de features."
        )

    # -----------------------------------------------------
    # Vérification sequence length
    # -----------------------------------------------------

    checkpoint_sequence_length = (
        checkpoint.get(
            "sequence_length",
            None
        )
    )

    if checkpoint_sequence_length is not None:

        print(
            "Checkpoint sequence length :",
            checkpoint_sequence_length
        )

    print(
        "Checkpoint feature dimension :",
        checkpoint_feature_dim
    )

    # -----------------------------------------------------
    # Création TimeGAN
    # -----------------------------------------------------

    model = TimeGAN(
        input_dim=feature_dim
    ).to(DEVICE)

    # -----------------------------------------------------
    # Charger Embedder
    # -----------------------------------------------------

    model.embedder.load_state_dict(
        checkpoint["embedder"]
    )

    # -----------------------------------------------------
    # Charger Recovery
    # -----------------------------------------------------

    model.recovery.load_state_dict(
        checkpoint["recovery"]
    )

    # -----------------------------------------------------
    # Charger Generator
    # -----------------------------------------------------

    model.generator.load_state_dict(
        checkpoint["generator"]
    )

    # -----------------------------------------------------
    # Charger Supervisor
    # -----------------------------------------------------

    model.supervisor.load_state_dict(
        checkpoint["supervisor"]
    )

    # -----------------------------------------------------
    # Charger Discriminator
    # -----------------------------------------------------

    model.discriminator.load_state_dict(
        checkpoint["discriminator"]
    )

    # -----------------------------------------------------
    # Evaluation mode
    # -----------------------------------------------------

    model.eval()

    print(
        "✓ Embedder loaded."
    )

    print(
        "✓ Recovery loaded."
    )

    print(
        "✓ Generator loaded."
    )

    print(
        "✓ Supervisor loaded."
    )

    print(
        "✓ Discriminator loaded."
    )

    print(
        "✓ TimeGAN model loaded successfully."
    )

    return model


# =========================================================
# GENERATE SYNTHETIC SEQUENCES
# =========================================================

def generate():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "             TIMEGAN SYNTHETIC GENERATION"
    )

    print(
        "=" * 70
    )

    # =====================================================
    # 1. CHECK TRAIN SEQUENCES
    # =====================================================

    print(
        "\n========== 1. LOADING REAL SEQUENCES =========="
    )

    if not TRAIN_SEQUENCE_PATH.exists():

        raise FileNotFoundError(
            "\nReal training sequences not found:\n"
            f"{TRAIN_SEQUENCE_PATH}\n\n"
            "Exécute preprocessing.py avant generate.py."
        )

    real_sequences = np.load(
        TRAIN_SEQUENCE_PATH
    ).astype(
        np.float32
    )

    print(
        "Real sequences shape :",
        real_sequences.shape
    )

    # -----------------------------------------------------
    # Vérification dimensions
    # -----------------------------------------------------

    if real_sequences.ndim != 3:

        raise ValueError(
            "\ntrain_sequences.npy doit avoir 3 dimensions :\n"
            "(number_of_sequences, sequence_length, features)\n"
            f"Shape reçue : {real_sequences.shape}"
        )

    # =====================================================
    # 2. DIMENSIONS
    # =====================================================

    num_real = (
        real_sequences.shape[0]
    )

    sequence_length = (
        real_sequences.shape[1]
    )

    feature_dim = (
        real_sequences.shape[2]
    )

    print(
        "\n========== 2. DATA INFORMATION =========="
    )

    print(
        "Real sequences      :",
        num_real
    )

    print(
        "Sequence length     :",
        sequence_length
    )

    print(
        "Feature dimension   :",
        feature_dim
    )

    # -----------------------------------------------------
    # Vérification attendue
    # -----------------------------------------------------

    if feature_dim != 68:

        print(
            "\n⚠ Attention : "
            f"{feature_dim} features détectées."
        )

        print(
            "Le projet actuel attend normalement "
            "68 features."
        )

    # =====================================================
    # 3. LOAD REAL LENGTHS
    # =====================================================

    print(
        "\n========== 3. LOADING REAL LENGTHS =========="
    )

    if not TRAIN_LENGTH_PATH.exists():

        raise FileNotFoundError(
            "\nTraining lengths not found:\n"
            f"{TRAIN_LENGTH_PATH}"
        )

    real_lengths = np.load(
        TRAIN_LENGTH_PATH
    ).astype(
        np.int64
    )

    print(
        "Real lengths shape :",
        real_lengths.shape
    )

    # -----------------------------------------------------
    # Vérification
    # -----------------------------------------------------

    if len(real_lengths) != num_real:

        raise ValueError(
            "\nNumber of lengths does not match "
            "number of sequences.\n"
            f"Sequences : {num_real}\n"
            f"Lengths   : {len(real_lengths)}"
        )

    # -----------------------------------------------------
    # Vérification longueurs
    # -----------------------------------------------------

    if np.any(
        real_lengths < 1
    ):

        raise ValueError(
            "Une longueur réelle est inférieure à 1."
        )

    if np.any(
        real_lengths > sequence_length
    ):

        raise ValueError(
            "\nUne longueur dépasse "
            "la longueur maximale.\n"
            f"Max length : {real_lengths.max()}\n"
            f"Sequence length : {sequence_length}"
        )

    print(
        "Min real length :",
        real_lengths.min()
    )

    print(
        "Max real length :",
        real_lengths.max()
    )

    print(
        "Mean real length :",
        f"{real_lengths.mean():.2f}"
    )

    # =====================================================
    # 4. LOAD MODEL
    # =====================================================

    model = load_model(
        feature_dim=feature_dim
    )

    # =====================================================
    # 5. NUMBER OF SYNTHETIC SEQUENCES
    # =====================================================

    num_synthetic = int(
        NUM_SYNTHETIC
    )

    if num_synthetic <= 0:

        raise ValueError(
            "NUM_SYNTHETIC doit être > 0."
        )

    print(
        "\n========== 4. GENERATION CONFIGURATION =========="
    )

    print(
        "Number of real sequences      :",
        num_real
    )

    print(
        "Number of synthetic sequences :",
        num_synthetic
    )

    print(
        "Sequence length               :",
        sequence_length
    )

    print(
        "Feature dimension             :",
        feature_dim
    )

    print(
        "Latent dimension              :",
        LATENT_DIM
    )

    print(
        "Device                        :",
        DEVICE
    )

    # =====================================================
    # 6. GENERATE LENGTHS
    # =====================================================

    print(
        "\n========== 5. GENERATING SEQUENCE LENGTHS =========="
    )

    # -----------------------------------------------------
    # On conserve la distribution réelle des longueurs.
    #
    # Exemple :
    #
    # réel :
    # 2 → beaucoup
    # 3 → beaucoup
    # 4 → quelques-uns
    # 5 → quelques-uns
    #
    # Les longueurs synthétiques sont tirées
    # selon cette même distribution.
    # -----------------------------------------------------

    synthetic_lengths = np.random.choice(
        real_lengths,
        size=num_synthetic,
        replace=True
    ).astype(
        np.int64
    )

    print(
        "Synthetic lengths shape :",
        synthetic_lengths.shape
    )

    print(
        "Synthetic min length :",
        synthetic_lengths.min()
    )

    print(
        "Synthetic max length :",
        synthetic_lengths.max()
    )

    print(
        "Synthetic mean length :",
        f"{synthetic_lengths.mean():.2f}"
    )

    # =====================================================
    # 7. GENERATE NOISE
    # =====================================================

    print(
        "\n========== 6. GENERATING NOISE =========="
    )

    with torch.inference_mode():

        z = torch.rand(
            num_synthetic,
            sequence_length,
            LATENT_DIM,
            device=DEVICE
        )

        print(
            "Noise shape :",
            z.shape
        )

        # =================================================
        # 8. GENERATOR
        # =================================================

        print(
            "\n========== 7. GENERATOR =========="
        )

        e_hat = model.generator(
            z
        )

        print(
            "Generator output :",
            e_hat.shape
        )

        # =================================================
        # 9. SUPERVISOR
        # =================================================

        print(
            "\n========== 8. SUPERVISOR =========="
        )

        h_hat = model.supervisor(
            e_hat
        )

        print(
            "Supervisor output :",
            h_hat.shape
        )

        # =================================================
        # 10. RECOVERY
        # =================================================

        print(
            "\n========== 9. RECOVERY =========="
        )

        synthetic = model.recovery(
            h_hat
        )

        print(
            "Recovery output :",
            synthetic.shape
        )

    # =====================================================
    # 11. TORCH → NUMPY
    # =====================================================

    synthetic = (
        synthetic
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    # =====================================================
    # 12. SHAPE CHECK
    # =====================================================

    expected_shape = (
        num_synthetic,
        sequence_length,
        feature_dim
    )

    if synthetic.shape != expected_shape:

        raise ValueError(
            "\nGenerated tensor has incorrect shape.\n"
            f"Expected : {expected_shape}\n"
            f"Received : {synthetic.shape}"
        )

    print(
        "\n✓ Generated shape correct :",
        synthetic.shape
    )

    # =====================================================
    # 13. FINITE CHECK
    # =====================================================

    print(
        "\n========== 10. FINITE CHECK =========="
    )

    if not np.isfinite(
        synthetic
    ).all():

        raise ValueError(
            "Les données synthétiques contiennent "
            "NaN ou Inf."
        )

    print(
        "✓ No NaN."
    )

    print(
        "✓ No Inf."
    )

    # =====================================================
    # 14. RANGE CHECK
    # =====================================================

    print(
        "\n========== 11. RANGE CHECK =========="
    )

    synthetic_min = (
        float(
            synthetic.min()
        )
    )

    synthetic_max = (
        float(
            synthetic.max()
        )
    )

    print(
        "Synthetic min :",
        synthetic_min
    )

    print(
        "Synthetic max :",
        synthetic_max
    )

    # -----------------------------------------------------
    # Recovery utilise Sigmoid.
    #
    # Donc normalement :
    #
    # 0 <= synthetic <= 1
    #
    # -----------------------------------------------------

    tolerance = 1e-6

    if (
        synthetic_min < -tolerance
        or synthetic_max > 1.0 + tolerance
    ):

        raise ValueError(
            "\nLes données synthétiques sortent de [0,1].\n"
            f"Min : {synthetic_min}\n"
            f"Max : {synthetic_max}\n\n"
            "Vérifie le Recovery et l'entraînement "
            "du TimeGAN."
        )

    print(
        "✓ Toutes les valeurs sont dans [0,1]."
    )

    # -----------------------------------------------------
    # Clip de sécurité
    # -----------------------------------------------------

    synthetic = np.clip(
        synthetic,
        0.0,
        1.0
    )

    # =====================================================
    # 15. APPLY LENGTH INFORMATION
    # =====================================================

    print(
        "\n========== 12. APPLYING LENGTHS =========="
    )

    # -----------------------------------------------------
    # IMPORTANT
    #
    # Le modèle génère toujours une séquence de longueur 5.
    #
    # Mais certaines séquences réelles ont :
    #
    # length = 2
    # length = 3
    # length = 4
    #
    # Les positions après la longueur réelle
    # correspondent au padding.
    #
    # On remet donc les positions padding à 0.
    # -----------------------------------------------------

    for i, length in enumerate(
        synthetic_lengths
    ):

        length = int(
            length
        )

        if length < sequence_length:

            synthetic[
                i,
                length:,
                :
            ] = 0.0

    print(
        "✓ Padding positions set to 0."
    )

    # =====================================================
    # 16. FINAL CHECK AFTER PADDING
    # =====================================================

    if not np.isfinite(
        synthetic
    ).all():

        raise ValueError(
            "NaN / Inf détecté après padding."
        )

    if synthetic.min() < 0.0:

        raise ValueError(
            "Valeur négative détectée après padding."
        )

    if synthetic.max() > 1.0:

        raise ValueError(
            "Valeur > 1 détectée après padding."
        )

    # =====================================================
    # 17. CREATE OUTPUT DIRECTORY
    # =====================================================

    OUTPUT_SEQUENCE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # =====================================================
    # 18. SAVE SYNTHETIC SEQUENCES
    # =====================================================

    print(
        "\n========== 13. SAVING =========="
    )

    np.save(
        OUTPUT_SEQUENCE_PATH,
        synthetic
    )

    np.save(
        OUTPUT_LENGTH_PATH,
        synthetic_lengths
    )

    print(
        "✓ Synthetic sequences saved :"
    )

    print(
        OUTPUT_SEQUENCE_PATH
    )

    print(
        "✓ Synthetic lengths saved :"
    )

    print(
        OUTPUT_LENGTH_PATH
    )

    # =====================================================
    # 19. FINAL STATISTICS
    # =====================================================

    print(
        "\n========== FINAL STATISTICS =========="
    )

    print(
        "Real sequences       :",
        num_real
    )

    print(
        "Synthetic sequences  :",
        num_synthetic
    )

    print(
        "Total sequences      :",
        num_real + num_synthetic
    )

    print(
        "Sequence length      :",
        sequence_length
    )

    print(
        "Features             :",
        feature_dim
    )

    print(
        "Synthetic min        :",
        f"{synthetic.min():.6f}"
    )

    print(
        "Synthetic max        :",
        f"{synthetic.max():.6f}"
    )

    print(
        "Synthetic mean       :",
        f"{synthetic.mean():.6f}"
    )

    print(
        "Synthetic std        :",
        f"{synthetic.std():.6f}"
    )

    # =====================================================
    # 20. LENGTH DISTRIBUTION
    # =====================================================

    unique_lengths, counts = np.unique(
        synthetic_lengths,
        return_counts=True
    )

    print(
        "\nSynthetic length distribution :"
    )

    for length, count in zip(
        unique_lengths,
        counts
    ):

        percentage = (
            count
            / num_synthetic
            * 100
        )

        print(
            f"  Length {length:2d} : "
            f"{count:4d} sequences "
            f"({percentage:6.2f}%)"
        )

    # =====================================================
    # 21. FINAL MESSAGE
    # =====================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "           SYNTHETIC GENERATION FINISHED"
    )

    print(
        "=" * 70
    )

    print(
        "\n✓ TimeGAN model loaded."
    )

    print(
        "✓ Synthetic sequences generated."
    )

    print(
        "✓ Sequence lengths generated."
    )

    print(
        "✓ Padding handled."
    )

    print(
        "✓ NaN / Inf checks passed."
    )

    print(
        "✓ [0,1] range check passed."
    )

    print(
        "✓ Files saved successfully."
    )

    return {
        "synthetic_sequences": synthetic,
        "synthetic_lengths": synthetic_lengths
    }


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    generate()
