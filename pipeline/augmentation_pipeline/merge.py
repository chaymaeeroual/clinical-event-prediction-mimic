import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

# -----------------------------
# REAL DATA
# -----------------------------

REAL_SEQUENCE_PATH = (
    "artifacts/train_sequences.npy"
)

REAL_LENGTH_PATH = (
    "artifacts/train_lengths.npy"
)

REAL_METADATA_PATH = (
    "artifacts/train_sequences_metadata.csv"
)


# -----------------------------
# SYNTHETIC DATA
# -----------------------------

SYNTHETIC_SEQUENCE_PATH = (
    "artifacts/synthetic_sequences.npy"
)

SYNTHETIC_LENGTH_PATH = (
    "artifacts/synthetic_lengths.npy"
)

SYNTHETIC_METADATA_PATH = (
    "artifacts/synthetic_sequences_metadata.csv"
)


# -----------------------------
# OUTPUT
# -----------------------------

OUTPUT_DIR = "artifacts/final"

OUTPUT_SEQUENCE_PATH = (
    "artifacts/final/final_sequences.npy"
)

OUTPUT_LENGTH_PATH = (
    "artifacts/final/final_lengths.npy"
)

OUTPUT_METADATA_PATH = (
    "artifacts/final/final_metadata.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("\n" + "=" * 70)
    print("                 LOADING DATA")
    print("=" * 70)

    # --------------------------------------------------------
    # REAL
    # --------------------------------------------------------

    print("\n========== REAL DATA ==========")

    real_sequences = np.load(
        REAL_SEQUENCE_PATH
    )

    real_lengths = np.load(
        REAL_LENGTH_PATH
    )

    real_metadata = pd.read_csv(
        REAL_METADATA_PATH
    )

    print(
        "Real sequences :",
        real_sequences.shape
    )

    print(
        "Real lengths   :",
        real_lengths.shape
    )

    print(
        "Real metadata  :",
        real_metadata.shape
    )

    # --------------------------------------------------------
    # SYNTHETIC
    # --------------------------------------------------------

    print("\n========== SYNTHETIC DATA ==========")

    synthetic_sequences = np.load(
        SYNTHETIC_SEQUENCE_PATH
    )

    synthetic_lengths = np.load(
        SYNTHETIC_LENGTH_PATH
    )

    synthetic_metadata = pd.read_csv(
        SYNTHETIC_METADATA_PATH
    )

    print(
        "Synthetic sequences :",
        synthetic_sequences.shape
    )

    print(
        "Synthetic lengths   :",
        synthetic_lengths.shape
    )

    print(
        "Synthetic metadata  :",
        synthetic_metadata.shape
    )

    return (
        real_sequences,
        real_lengths,
        real_metadata,
        synthetic_sequences,
        synthetic_lengths,
        synthetic_metadata
    )


# ============================================================
# VALIDATION
# ============================================================

def validate_data(
    real_sequences,
    real_lengths,
    real_metadata,
    synthetic_sequences,
    synthetic_lengths,
    synthetic_metadata
):

    print("\n" + "=" * 70)
    print("                 VALIDATION")
    print("=" * 70)

    # --------------------------------------------------------
    # REAL
    # --------------------------------------------------------

    if len(real_sequences) != len(real_lengths):

        raise ValueError(
            "REAL : nombre de séquences différent "
            "du nombre de longueurs."
        )

    if len(real_sequences) != len(real_metadata):

        raise ValueError(
            "REAL : nombre de séquences différent "
            "du nombre de lignes metadata."
        )

    # --------------------------------------------------------
    # SYNTHETIC
    # --------------------------------------------------------

    if len(synthetic_sequences) != len(
        synthetic_lengths
    ):

        raise ValueError(
            "SYNTHETIC : nombre de séquences différent "
            "du nombre de longueurs."
        )

    if len(synthetic_sequences) != len(
        synthetic_metadata
    ):

        raise ValueError(
            "SYNTHETIC : nombre de séquences différent "
            "du nombre de lignes metadata."
        )

    # --------------------------------------------------------
    # DIMENSIONS
    # --------------------------------------------------------

    if (
        real_sequences.shape[1:]
        != synthetic_sequences.shape[1:]
    ):

        raise ValueError(
            "Les dimensions des séquences réelles "
            "et synthétiques sont différentes."
        )

    # --------------------------------------------------------
    # FEATURES
    # --------------------------------------------------------

    real_features = real_sequences.shape[2]

    synthetic_features = synthetic_sequences.shape[2]

    if real_features != 68:

        raise ValueError(
            f"REAL : {real_features} features au lieu de 68."
        )

    if synthetic_features != 68:

        raise ValueError(
            f"SYNTHETIC : {synthetic_features} "
            "features au lieu de 68."
        )

    # --------------------------------------------------------
    # FINITE
    # --------------------------------------------------------

    if not np.isfinite(real_sequences).all():

        raise ValueError(
            "REAL : NaN ou Inf détecté."
        )

    if not np.isfinite(synthetic_sequences).all():

        raise ValueError(
            "SYNTHETIC : NaN ou Inf détecté."
        )

    # --------------------------------------------------------
    # RANGE
    # --------------------------------------------------------

    if (
        real_sequences.min() < 0
        or real_sequences.max() > 1
    ):

        raise ValueError(
            "REAL : valeurs hors de [0,1]."
        )

    if (
        synthetic_sequences.min() < 0
        or synthetic_sequences.max() > 1
    ):

        raise ValueError(
            "SYNTHETIC : valeurs hors de [0,1]."
        )

    print("✓ Nombre de features : 68")
    print("✓ Dimensions compatibles")
    print("✓ Longueurs compatibles")
    print("✓ Metadata compatibles")
    print("✓ Aucun NaN")
    print("✓ Aucun Inf")
    print("✓ Toutes les valeurs dans [0,1]")


# ============================================================
# NORMALISER LES METADATA
# ============================================================

def prepare_metadata(
    real_metadata,
    synthetic_metadata,
    real_count
):

    print("\n" + "=" * 70)
    print("                 PREPARING METADATA")
    print("=" * 70)

    real_metadata = real_metadata.copy()

    synthetic_metadata = synthetic_metadata.copy()

    # --------------------------------------------------------
    # Vérifier les colonnes
    # --------------------------------------------------------

    required_columns = [
        "sequence_id",
        "subject_id",
        "hadm_id",
        "sequence_length",
        "source"
    ]

    for column in required_columns:

        if column not in real_metadata.columns:

            raise ValueError(
                f"Colonne '{column}' absente "
                "des metadata REAL."
            )

        if column not in synthetic_metadata.columns:

            raise ValueError(
                f"Colonne '{column}' absente "
                "des metadata SYNTHETIC."
            )

    # --------------------------------------------------------
    # REAL
    # --------------------------------------------------------

    real_metadata["source"] = "real"

    # Les IDs réels gardent leur valeur.
    # On garde les sequence_id réels : 0 -> 153

    real_metadata = real_metadata.sort_values(
        "sequence_id"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # SYNTHETIC
    # --------------------------------------------------------

    synthetic_metadata["source"] = "synthetic"

    # --------------------------------------------------------
    # IMPORTANT
    # --------------------------------------------------------
    #
    # Les sequence_id synthétiques doivent être uniques
    # dans le dataset final.
    #
    # On les décale après les IDs réels.
    #
    # REAL :
    # 0 ... 153
    #
    # SYNTHETIC :
    # 154 ... 307
    #
    # --------------------------------------------------------

    synthetic_metadata = synthetic_metadata.sort_values(
        "sequence_id"
    ).reset_index(drop=True)

    synthetic_metadata["sequence_id"] = (
        np.arange(
            len(synthetic_metadata)
        )
        + real_count
    )

    # --------------------------------------------------------
    # Metadata finale
    # --------------------------------------------------------

    final_metadata = pd.concat(
        [
            real_metadata,
            synthetic_metadata
        ],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Vérification sequence_id
    # --------------------------------------------------------

    expected_ids = np.arange(
        len(final_metadata)
    )

    actual_ids = (
        final_metadata["sequence_id"]
        .to_numpy()
    )

    if not np.array_equal(
        actual_ids,
        expected_ids
    ):

        raise ValueError(
            "Les sequence_id finaux ne sont pas "
            "continus de 0 à N-1."
        )

    print(
        "Real metadata      :",
        len(real_metadata)
    )

    print(
        "Synthetic metadata :",
        len(synthetic_metadata)
    )

    print(
        "Final metadata     :",
        len(final_metadata)
    )

    print(
        "\nSource distribution :"
    )

    print(
        final_metadata["source"].value_counts()
    )

    return final_metadata


# ============================================================
# MERGE SEQUENCES
# ============================================================

def merge_sequences(
    real_sequences,
    synthetic_sequences
):

    print("\n" + "=" * 70)
    print("                 MERGING SEQUENCES")
    print("=" * 70)

    # --------------------------------------------------------
    # REAL + SYNTHETIC
    # --------------------------------------------------------

    final_sequences = np.concatenate(
        [
            real_sequences,
            synthetic_sequences
        ],
        axis=0
    )

    print(
        "Real sequences      :",
        len(real_sequences)
    )

    print(
        "Synthetic sequences :",
        len(synthetic_sequences)
    )

    print(
        "Final sequences     :",
        len(final_sequences)
    )

    print(
        "Final shape         :",
        final_sequences.shape
    )

    return final_sequences


# ============================================================
# MERGE LENGTHS
# ============================================================

def merge_lengths(
    real_lengths,
    synthetic_lengths
):

    print("\n========== MERGING LENGTHS ==========")

    final_lengths = np.concatenate(
        [
            real_lengths,
            synthetic_lengths
        ],
        axis=0
    )

    print(
        "Final lengths shape :",
        final_lengths.shape
    )

    return final_lengths


# ============================================================
# FINAL VALIDATION
# ============================================================

def final_check(
    final_sequences,
    final_lengths,
    final_metadata
):

    print("\n" + "=" * 70)
    print("                 FINAL CHECK")
    print("=" * 70)

    # --------------------------------------------------------
    # Nombre
    # --------------------------------------------------------

    if len(final_sequences) != len(final_lengths):

        raise ValueError(
            "Nombre de séquences différent "
            "du nombre de longueurs."
        )

    if len(final_sequences) != len(final_metadata):

        raise ValueError(
            "Nombre de séquences différent "
            "du nombre de metadata."
        )

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    if final_sequences.shape[2] != 68:

        raise ValueError(
            "Le dataset final ne contient pas 68 features."
        )

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    if final_metadata["sequence_id"].duplicated().any():

        raise ValueError(
            "Des sequence_id sont dupliqués."
        )

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    real_count = (
        final_metadata["source"]
        .eq("real")
        .sum()
    )

    synthetic_count = (
        final_metadata["source"]
        .eq("synthetic")
        .sum()
    )

    if real_count != 154:

        raise ValueError(
            f"Nombre de séquences réelles incorrect : "
            f"{real_count}"
        )

    if synthetic_count != 154:

        raise ValueError(
            f"Nombre de séquences synthétiques incorrect : "
            f"{synthetic_count}"
        )

    # --------------------------------------------------------
    # FINITE
    # --------------------------------------------------------

    if not np.isfinite(
        final_sequences
    ).all():

        raise ValueError(
            "NaN ou Inf détecté dans les séquences finales."
        )

    # --------------------------------------------------------
    # RANGE
    # --------------------------------------------------------

    if (
        final_sequences.min() < 0
        or final_sequences.max() > 1
    ):

        raise ValueError(
            "Valeurs hors de [0,1] dans le dataset final."
        )

    # --------------------------------------------------------
    # RESULTATS
    # --------------------------------------------------------

    print(
        "✓ Nombre total de séquences correct."
    )

    print(
        "✓ Real      :",
        real_count
    )

    print(
        "✓ Synthetic :",
        synthetic_count
    )

    print(
        "\nFinal sequences shape :",
        final_sequences.shape
    )

    print(
        "Final lengths shape   :",
        final_lengths.shape
    )

    print(
        "Final metadata shape  :",
        final_metadata.shape
    )

    print(
        "\nFeatures :",
        final_sequences.shape[2]
    )

    print(
        "Sequence length :",
        final_sequences.shape[1]
    )


# ============================================================
# SAVE
# ============================================================

def save_data(
    final_sequences,
    final_lengths,
    final_metadata
):

    print("\n" + "=" * 70)
    print("                 SAVING FINAL DATA")
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Sequences
    # --------------------------------------------------------

    np.save(
        OUTPUT_SEQUENCE_PATH,
        final_sequences
    )

    print(
        "✓ Sequences saved :"
    )

    print(
        OUTPUT_SEQUENCE_PATH
    )

    # --------------------------------------------------------
    # Lengths
    # --------------------------------------------------------

    np.save(
        OUTPUT_LENGTH_PATH,
        final_lengths
    )

    print(
        "✓ Lengths saved :"
    )

    print(
        OUTPUT_LENGTH_PATH
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    final_metadata.to_csv(
        OUTPUT_METADATA_PATH,
        index=False
    )

    print(
        "✓ Metadata saved :"
    )

    print(
        OUTPUT_METADATA_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 70)
    print("          REAL + SYNTHETIC DATA MERGE")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    (
        real_sequences,
        real_lengths,
        real_metadata,
        synthetic_sequences,
        synthetic_lengths,
        synthetic_metadata
    ) = load_data()

    # --------------------------------------------------------
    # VALIDATE
    # --------------------------------------------------------

    validate_data(
        real_sequences,
        real_lengths,
        real_metadata,
        synthetic_sequences,
        synthetic_lengths,
        synthetic_metadata
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    final_metadata = prepare_metadata(
        real_metadata,
        synthetic_metadata,
        real_count=len(real_sequences)
    )

    # --------------------------------------------------------
    # SEQUENCES
    # --------------------------------------------------------

    final_sequences = merge_sequences(
        real_sequences,
        synthetic_sequences
    )

    # --------------------------------------------------------
    # LENGTHS
    # --------------------------------------------------------

    final_lengths = merge_lengths(
        real_lengths,
        synthetic_lengths
    )

    # --------------------------------------------------------
    # FINAL CHECK
    # --------------------------------------------------------

    final_check(
        final_sequences,
        final_lengths,
        final_metadata
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    save_data(
        final_sequences,
        final_lengths,
        final_metadata
    )

    # --------------------------------------------------------
    # STATISTICS
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("                 FINAL STATISTICS")
    print("=" * 70)

    print(
        "Total sequences :",
        final_sequences.shape[0]
    )

    print(
        "Sequence length :",
        final_sequences.shape[1]
    )

    print(
        "Features        :",
        final_sequences.shape[2]
    )

    print(
        "Mean length     :",
        f"{final_lengths.mean():.4f}"
    )

    print(
        "Min value       :",
        f"{final_sequences.min():.6f}"
    )

    print(
        "Max value       :",
        f"{final_sequences.max():.6f}"
    )

    print("\nSource distribution:")

    print(
        final_metadata[
            "source"
        ].value_counts()
    )

    print("\n" + "=" * 70)
    print("                 MERGE FINISHED")
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()