
import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCES_PATH = (
    "artifacts/train_sequences.npy"
)

LENGTHS_PATH = (
    "artifacts/train_lengths.npy"
)

IDS_PATH = (
    "artifacts/train_sequence_ids.npy"
)

OUTPUT_PATH = (
    "artifacts/train_sequences_metadata.csv"
)


# ============================================================
# LOAD REAL DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("          PREPARE REAL SEQUENCE METADATA")
    print("=" * 70)

    # --------------------------------------------------------
    # Sequences
    # --------------------------------------------------------

    if not os.path.exists(SEQUENCES_PATH):

        raise FileNotFoundError(
            f"Sequences introuvables : "
            f"{SEQUENCES_PATH}"
        )

    sequences = np.load(
        SEQUENCES_PATH
    )

    print(
        "\nSequences shape :",
        sequences.shape
    )

    # --------------------------------------------------------
    # Lengths
    # --------------------------------------------------------

    if not os.path.exists(LENGTHS_PATH):

        raise FileNotFoundError(
            f"Lengths introuvables : "
            f"{LENGTHS_PATH}"
        )

    lengths = np.load(
        LENGTHS_PATH
    )

    print(
        "Lengths shape   :",
        lengths.shape
    )

    # --------------------------------------------------------
    # Sequence IDs
    # --------------------------------------------------------

    if not os.path.exists(IDS_PATH):

        raise FileNotFoundError(
            f"Sequence IDs introuvables : "
            f"{IDS_PATH}"
        )

    sequence_ids = np.load(
        IDS_PATH,
        allow_pickle=True
    )

    print(
        "Sequence IDs shape :",
        sequence_ids.shape
    )

    return (
        sequences,
        lengths,
        sequence_ids
    )


# ============================================================
# NORMALIZE ID ARRAY FORMAT
# ============================================================

def normalize_ids(sequence_ids):

    print("\n" + "=" * 70)
    print("                 ID ANALYSIS")
    print("=" * 70)

    print(
        "Original ID shape :",
        sequence_ids.shape
    )

    print(
        "Original ID dtype :",
        sequence_ids.dtype
    )

    # --------------------------------------------------------
    # Cas attendu :
    #
    # (154, 2)
    #
    # colonne 0 = subject_id
    # colonne 1 = hadm_id
    # --------------------------------------------------------

    if sequence_ids.ndim != 2:

        raise ValueError(
            "train_sequences_ids.npy doit être "
            "un tableau 2D de forme "
            "(nombre_sequences, 2)."
        )

    if sequence_ids.shape[1] != 2:

        raise ValueError(
            "train_sequences_ids.npy doit contenir "
            "exactement 2 colonnes : "
            "subject_id et hadm_id."
        )

    print(
        "✓ 2 colonnes détectées."
    )

    print(
        "✓ Colonne 0 → subject_id"
    )

    print(
        "✓ Colonne 1 → hadm_id"
    )

    return sequence_ids


# ============================================================
# CREATE METADATA
# ============================================================

def create_metadata(
    sequences,
    lengths,
    sequence_ids
):

    print("\n" + "=" * 70)
    print("              CREATION METADATA")
    print("=" * 70)

    num_sequences = sequences.shape[0]

    # --------------------------------------------------------
    # Vérification nombre de séquences
    # --------------------------------------------------------

    if len(lengths) != num_sequences:

        raise ValueError(
            "Nombre de lengths différent "
            "du nombre de séquences."
        )

    if len(sequence_ids) != num_sequences:

        raise ValueError(
            "Nombre de sequence IDs différent "
            "du nombre de séquences."
        )

    print(
        "Nombre de séquences :",
        num_sequences
    )

    # --------------------------------------------------------
    # Extraction IDs
    # --------------------------------------------------------

    subject_ids = sequence_ids[:, 0]

    hadm_ids = sequence_ids[:, 1]

    # --------------------------------------------------------
    # Vérification valeurs manquantes
    # --------------------------------------------------------

    if pd.isna(subject_ids).any():

        raise ValueError(
            "Des subject_id sont manquants."
        )

    if pd.isna(hadm_ids).any():

        raise ValueError(
            "Des hadm_id sont manquants."
        )

    # --------------------------------------------------------
    # Création DataFrame
    # --------------------------------------------------------

    metadata = pd.DataFrame(
        {
            "sequence_id": np.arange(
                num_sequences
            ),

            "subject_id": subject_ids,

            "hadm_id": hadm_ids,

            "sequence_length": lengths.astype(
                int
            ),

            "source": "real"
        }
    )

    return metadata


# ============================================================
# CHECK SEQUENCE / ID CORRESPONDENCE
# ============================================================

def check_correspondence(
    sequences,
    lengths,
    sequence_ids,
    metadata
):

    print("\n" + "=" * 70)
    print("              CORRESPONDENCE CHECK")
    print("=" * 70)

    # --------------------------------------------------------
    # Number of sequences
    # --------------------------------------------------------

    expected = sequences.shape[0]

    if len(metadata) != expected:

        raise ValueError(
            "Nombre de metadata incorrect."
        )

    print(
        "✓ Nombre de séquences :",
        expected
    )

    # --------------------------------------------------------
    # Sequence IDs
    # --------------------------------------------------------

    expected_sequence_ids = np.arange(
        expected
    )

    actual_sequence_ids = metadata[
        "sequence_id"
    ].to_numpy()

    if not np.array_equal(
        expected_sequence_ids,
        actual_sequence_ids
    ):

        raise ValueError(
            "Les sequence_id ne correspondent "
            "pas à l'ordre des séquences."
        )

    print(
        "✓ sequence_id : 0 →",
        expected - 1
    )

    # --------------------------------------------------------
    # Length correspondence
    # --------------------------------------------------------

    metadata_lengths = metadata[
        "sequence_length"
    ].to_numpy()

    if not np.array_equal(
        metadata_lengths,
        lengths.astype(int)
    ):

        raise ValueError(
            "Les longueurs ne correspondent "
            "pas à train_lengths.npy."
        )

    print(
        "✓ Les longueurs correspondent."
    )

    # --------------------------------------------------------
    # ID correspondence
    # --------------------------------------------------------

    if not np.array_equal(
        metadata["subject_id"].to_numpy(),
        sequence_ids[:, 0]
    ):

        raise ValueError(
            "Les subject_id ne correspondent "
            "pas à train_sequences_ids.npy."
        )

    if not np.array_equal(
        metadata["hadm_id"].to_numpy(),
        sequence_ids[:, 1]
    ):

        raise ValueError(
            "Les hadm_id ne correspondent "
            "pas à train_sequences_ids.npy."
        )

    print(
        "✓ subject_id correctement associés."
    )

    print(
        "✓ hadm_id correctement associés."
    )


# ============================================================
# SAVE
# ============================================================

def save_metadata(metadata):

    os.makedirs(
        os.path.dirname(
            OUTPUT_PATH
        ),
        exist_ok=True
    )

    metadata.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 70)
    print("                    SAVE")
    print("=" * 70)

    print(
        "\n✓ Metadata sauvegardée :"
    )

    print(
        OUTPUT_PATH
    )


# ============================================================
# FINAL CHECK
# ============================================================

def final_check(
    metadata,
    sequences,
    lengths
):

    print("\n" + "=" * 70)
    print("                 FINAL CHECK")
    print("=" * 70)

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    print(
        "Real sequences shape :",
        sequences.shape
    )

    print(
        "Real lengths shape   :",
        lengths.shape
    )

    print(
        "Metadata shape       :",
        metadata.shape
    )

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    print(
        "\nUnique subject_id :",
        metadata["subject_id"].nunique()
    )

    print(
        "Unique hadm_id    :",
        metadata["hadm_id"].nunique()
    )

    # --------------------------------------------------------
    # Sources
    # --------------------------------------------------------

    print(
        "\nSource distribution :"
    )

    print(
        metadata["source"].value_counts()
    )

    # --------------------------------------------------------
    # Length distribution
    # --------------------------------------------------------

    print(
        "\nLength distribution :"
    )

    print(
        metadata[
            "sequence_length"
        ].value_counts()
        .sort_index()
    )

    # --------------------------------------------------------
    # Preview
    # --------------------------------------------------------

    print(
        "\n========== FIRST 10 SEQUENCES =========="
    )

    print(
        metadata.head(10).to_string(
            index=False
        )
    )

    print(
        "\n========== LAST 5 SEQUENCES =========="
    )

    print(
        metadata.tail(5).to_string(
            index=False
        )
    )

    print(
        "\n✓ REAL METADATA VALIDATED."
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # 1. Load
    # --------------------------------------------------------

    (
        sequences,
        lengths,
        sequence_ids
    ) = load_data()

    # --------------------------------------------------------
    # 2. Analyze IDs
    # --------------------------------------------------------

    sequence_ids = normalize_ids(
        sequence_ids
    )

    # --------------------------------------------------------
    # 3. Create metadata
    # --------------------------------------------------------

    metadata = create_metadata(
        sequences,
        lengths,
        sequence_ids
    )

    # --------------------------------------------------------
    # 4. Check correspondence
    # --------------------------------------------------------

    check_correspondence(
        sequences,
        lengths,
        sequence_ids,
        metadata
    )

    # --------------------------------------------------------
    # 5. Save
    # --------------------------------------------------------

    save_metadata(
        metadata
    )

    # --------------------------------------------------------
    # 6. Final check
    # --------------------------------------------------------

    final_check(
        metadata,
        sequences,
        lengths
    )

    print("\n" + "=" * 70)
    print("     REAL SEQUENCE METADATA PREPARATION FINISHED")
    print("=" * 70)
