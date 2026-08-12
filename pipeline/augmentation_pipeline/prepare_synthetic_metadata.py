import os
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCES_PATH = (
    "artifacts/synthetic_sequences.npy"
)

LENGTHS_PATH = (
    "artifacts/synthetic_lengths.npy"
)

OUTPUT_PATH = (
    "artifacts/synthetic_sequences_metadata.csv"
)


# ============================================================
# LOAD SYNTHETIC DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("       PREPARE SYNTHETIC SEQUENCE METADATA")
    print("=" * 70)

    # --------------------------------------------------------
    # Synthetic sequences
    # --------------------------------------------------------

    if not os.path.exists(SEQUENCES_PATH):

        raise FileNotFoundError(
            f"Synthetic sequences introuvables : "
            f"{SEQUENCES_PATH}"
        )

    sequences = np.load(
        SEQUENCES_PATH
    )

    print(
        "\nSynthetic sequences shape :",
        sequences.shape
    )

    # --------------------------------------------------------
    # Synthetic lengths
    # --------------------------------------------------------

    if not os.path.exists(LENGTHS_PATH):

        raise FileNotFoundError(
            f"Synthetic lengths introuvables : "
            f"{LENGTHS_PATH}"
        )

    lengths = np.load(
        LENGTHS_PATH
    )

    print(
        "Synthetic lengths shape   :",
        lengths.shape
    )

    return sequences, lengths


# ============================================================
# CREATE SYNTHETIC IDS
# ============================================================

def create_synthetic_ids(num_sequences):

    print("\n" + "=" * 70)
    print("              CREATION SYNTHETIC IDS")
    print("=" * 70)

    # --------------------------------------------------------
    # Sequence IDs
    # --------------------------------------------------------

    sequence_ids = np.arange(
        num_sequences
    )

    # --------------------------------------------------------
    # Synthetic subject IDs
    #
    # Ils sont volontairement différents des vrais IDs.
    # --------------------------------------------------------

    subject_ids = [
        f"SYN_{i:06d}"
        for i in range(
            1,
            num_sequences + 1
        )
    ]

    # --------------------------------------------------------
    # Synthetic admission IDs
    # --------------------------------------------------------

    hadm_ids = [
        f"SYN_ADM_{i:06d}"
        for i in range(
            1,
            num_sequences + 1
        )
    ]

    return (
        sequence_ids,
        subject_ids,
        hadm_ids
    )


# ============================================================
# CREATE METADATA
# ============================================================

def create_metadata(
    sequences,
    lengths
):

    print("\n" + "=" * 70)
    print("              CREATION METADATA")
    print("=" * 70)

    # --------------------------------------------------------
    # Nombre de séquences
    # --------------------------------------------------------

    num_sequences = sequences.shape[0]

    sequence_length = sequences.shape[1]

    feature_dim = sequences.shape[2]

    print(
        "Number of sequences :",
        num_sequences
    )

    print(
        "Sequence length     :",
        sequence_length
    )

    print(
        "Number of features  :",
        feature_dim
    )

    # --------------------------------------------------------
    # Vérification lengths
    # --------------------------------------------------------

    if len(lengths) != num_sequences:

        raise ValueError(
            f"Nombre de lengths ({len(lengths)}) "
            f"différent du nombre de séquences "
            f"({num_sequences})."
        )

    # --------------------------------------------------------
    # Vérification des longueurs
    # --------------------------------------------------------

    if np.any(lengths < 1):

        raise ValueError(
            "Une longueur synthétique est <= 0."
        )

    if np.any(lengths > sequence_length):

        raise ValueError(
            "Une longueur synthétique dépasse "
            "la longueur maximale."
        )

    # --------------------------------------------------------
    # Création des IDs
    # --------------------------------------------------------

    (
        sequence_ids,
        subject_ids,
        hadm_ids
    ) = create_synthetic_ids(
        num_sequences
    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = pd.DataFrame(
        {
            "sequence_id": sequence_ids,

            "subject_id": subject_ids,

            "hadm_id": hadm_ids,

            "sequence_length": lengths.astype(
                int
            ),

            "source": "synthetic"
        }
    )

    return metadata


# ============================================================
# CHECK SYNTHETIC IDS
# ============================================================

def check_ids(metadata):

    print("\n" + "=" * 70)
    print("                 SYNTHETIC ID CHECK")
    print("=" * 70)

    # --------------------------------------------------------
    # Subject IDs uniques
    # --------------------------------------------------------

    if (
        metadata["subject_id"]
        .duplicated()
        .any()
    ):

        raise ValueError(
            "Des synthetic subject_id sont dupliqués."
        )

    print(
        "✓ Tous les subject_id synthétiques sont uniques."
    )

    # --------------------------------------------------------
    # Admission IDs uniques
    # --------------------------------------------------------

    if (
        metadata["hadm_id"]
        .duplicated()
        .any()
    ):

        raise ValueError(
            "Des synthetic hadm_id sont dupliqués."
        )

    print(
        "✓ Tous les hadm_id synthétiques sont uniques."
    )

    # --------------------------------------------------------
    # Prefix
    # --------------------------------------------------------

    invalid_subjects = metadata[
        ~metadata["subject_id"]
        .astype(str)
        .str.startswith("SYN_")
    ]

    if len(invalid_subjects) > 0:

        raise ValueError(
            "Certains subject_id synthétiques "
            "ne commencent pas par SYN_."
        )

    print(
        "✓ Prefix SYN_ correct."
    )

    invalid_hadm = metadata[
        ~metadata["hadm_id"]
        .astype(str)
        .str.startswith("SYN_ADM_")
    ]

    if len(invalid_hadm) > 0:

        raise ValueError(
            "Certains hadm_id synthétiques "
            "ne commencent pas par SYN_ADM_."
        )

    print(
        "✓ Prefix SYN_ADM_ correct."
    )


# ============================================================
# FINAL CHECK
# ============================================================

def final_check(
    sequences,
    lengths,
    metadata
):

    print("\n" + "=" * 70)
    print("                 FINAL CHECK")
    print("=" * 70)

    # --------------------------------------------------------
    # Nombre de séquences
    # --------------------------------------------------------

    if len(metadata) != sequences.shape[0]:

        raise ValueError(
            "Le nombre de metadata ne correspond "
            "pas au nombre de séquences."
        )

    print(
        "✓ Nombre de séquences :",
        len(metadata)
    )

    # --------------------------------------------------------
    # Sequence IDs
    # --------------------------------------------------------

    expected_sequence_ids = np.arange(
        sequences.shape[0]
    )

    actual_sequence_ids = metadata[
        "sequence_id"
    ].to_numpy()

    if not np.array_equal(
        expected_sequence_ids,
        actual_sequence_ids
    ):

        raise ValueError(
            "Les sequence_id ne sont pas corrects."
        )

    print(
        "✓ sequence_id : 0 →",
        sequences.shape[0] - 1
    )

    # --------------------------------------------------------
    # Lengths
    # --------------------------------------------------------

    metadata_lengths = metadata[
        "sequence_length"
    ].to_numpy()

    if not np.array_equal(
        metadata_lengths,
        lengths.astype(int)
    ):

        raise ValueError(
            "Les sequence_length ne correspondent "
            "pas à synthetic_lengths.npy."
        )

    print(
        "✓ Les longueurs correspondent."
    )

    # --------------------------------------------------------
    # Source
    # --------------------------------------------------------

    if not (
        metadata["source"] == "synthetic"
    ).all():

        raise ValueError(
            "La colonne source contient "
            "des valeurs incorrectes."
        )

    print(
        "✓ Source = synthetic pour toutes les séquences."
    )

    # --------------------------------------------------------
    # Shape
    # --------------------------------------------------------

    print(
        "\nSynthetic sequences shape :",
        sequences.shape
    )

    print(
        "Synthetic lengths shape   :",
        lengths.shape
    )

    print(
        "Synthetic metadata shape  :",
        metadata.shape
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print(
        "\n========== SYNTHETIC LENGTH DISTRIBUTION =========="
    )

    distribution = (
        metadata["sequence_length"]
        .value_counts()
        .sort_index()
    )

    for length, count in distribution.items():

        percentage = (
            count /
            len(metadata)
            * 100
        )

        print(
            f"Length {length} : "
            f"{count:3d} sequences "
            f"({percentage:6.2f}%)"
        )

    # --------------------------------------------------------
    # Preview
    # --------------------------------------------------------

    print(
        "\n========== FIRST 10 SYNTHETIC SEQUENCES =========="
    )

    print(
        metadata.head(10).to_string(
            index=False
        )
    )

    print(
        "\n========== LAST 5 SYNTHETIC SEQUENCES =========="
    )

    print(
        metadata.tail(5).to_string(
            index=False
        )
    )

    print(
        "\n✓ SYNTHETIC METADATA VALIDATED."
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
        "\n✓ Synthetic metadata sauvegardée :"
    )

    print(
        OUTPUT_PATH
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # 1. Load
    # --------------------------------------------------------

    sequences, lengths = load_data()

    # --------------------------------------------------------
    # 2. Create metadata
    # --------------------------------------------------------

    metadata = create_metadata(
        sequences,
        lengths
    )

    # --------------------------------------------------------
    # 3. Check IDs
    # --------------------------------------------------------

    check_ids(
        metadata
    )

    # --------------------------------------------------------
    # 4. Final check
    # --------------------------------------------------------

    final_check(
        sequences,
        lengths,
        metadata
    )

    # --------------------------------------------------------
    # 5. Save
    # --------------------------------------------------------

    save_metadata(
        metadata
    )

    print("\n" + "=" * 70)
    print("   SYNTHETIC SEQUENCE METADATA PREPARATION FINISHED")
    print("=" * 70)