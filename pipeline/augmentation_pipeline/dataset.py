import os
import numpy as np
import torch

from torch.utils.data import Dataset, DataLoader

from config import (
    TRAIN_SEQUENCE_PATH,
    TRAIN_LENGTH_PATH,
    TRAIN_MASK_PATH,
    BATCH_SIZE,
    INPUT_DIM
)


# ============================================================
# TIMEGAN DATASET
# ============================================================

class TimeGANDataset(Dataset):

    def __init__(
        self,
        sequence_path=TRAIN_SEQUENCE_PATH,
        length_path=TRAIN_LENGTH_PATH,
        mask_path=TRAIN_MASK_PATH
    ):

        # ====================================================
        # 1. Vérification des fichiers
        # ====================================================

        if not os.path.exists(sequence_path):

            raise FileNotFoundError(
                f"\nSequence file not found:\n"
                f"{sequence_path}\n\n"
                f"Le preprocessing doit être exécuté "
                f"avant dataset.py."
            )

        if not os.path.exists(length_path):

            raise FileNotFoundError(
                f"\nLength file not found:\n"
                f"{length_path}\n\n"
                f"Le preprocessing doit être exécuté "
                f"avant dataset.py."
            )

        if not os.path.exists(mask_path):

            raise FileNotFoundError(
                f"\nMask file not found:\n"
                f"{mask_path}\n\n"
                f"Le preprocessing doit générer "
                f"train_mask.npy avant dataset.py."
            )

        # ====================================================
        # 2. Chargement des séquences
        # ====================================================

        print("\nLoading sequences...")

        self.sequences = np.load(
            sequence_path
        ).astype(np.float32)

        print(
            "Sequences shape :",
            self.sequences.shape
        )

        # ====================================================
        # 3. Chargement des longueurs
        # ====================================================

        print("\nLoading lengths...")

        self.lengths = np.load(
            length_path
        ).astype(np.int64)

        print(
            "Lengths shape :",
            self.lengths.shape
        )

        # ====================================================
        # 4. Chargement du mask
        # ====================================================

        print("\nLoading masks...")

        self.mask = np.load(
            mask_path
        ).astype(np.float32)

        print(
            "Mask shape :",
            self.mask.shape
        )

        # ====================================================
        # 5. Vérification des dimensions des séquences
        # ====================================================

        if self.sequences.ndim != 3:

            raise ValueError(
                "\nSequences must have 3 dimensions:\n"
                "(number_of_sequences, sequence_length, features)\n"
                f"Received : {self.sequences.shape}"
            )

        # ====================================================
        # 6. Vérification des 68 FEATURES
        # ====================================================

        if self.sequences.shape[2] != INPUT_DIM:

            raise ValueError(
                "\nIncorrect number of features.\n"
                f"Expected : {INPUT_DIM}\n"
                f"Received : {self.sequences.shape[2]}\n\n"
                "La référence doit être train_sequences.npy "
                "avec exactement 68 features."
            )

        # ====================================================
        # 7. Vérification du nombre de séquences
        # ====================================================

        if len(self.sequences) != len(self.lengths):

            raise ValueError(
                "\nNumber of sequences and lengths "
                "are different.\n"
                f"Sequences : {len(self.sequences)}\n"
                f"Lengths   : {len(self.lengths)}"
            )

        if len(self.sequences) != len(self.mask):

            raise ValueError(
                "\nNumber of sequences and masks "
                "are different.\n"
                f"Sequences : {len(self.sequences)}\n"
                f"Masks     : {len(self.mask)}"
            )

        # ====================================================
        # 8. Vérification de la dimension du MASK
        # ====================================================

        expected_mask_shape = (
            self.sequences.shape[0],
            self.sequences.shape[1]
        )

        if self.mask.shape != expected_mask_shape:

            raise ValueError(
                "\nIncorrect mask shape.\n"
                f"Expected : {expected_mask_shape}\n"
                f"Received : {self.mask.shape}"
            )

        # ====================================================
        # 9. Vérification des longueurs
        # ====================================================

        sequence_length = self.sequences.shape[1]

        if np.any(self.lengths < 1):

            raise ValueError(
                "\nLengths must be >= 1."
            )

        if np.any(self.lengths > sequence_length):

            raise ValueError(
                "\nA sequence length is greater than "
                "the maximum sequence length.\n"
                f"Maximum allowed : {sequence_length}\n"
                f"Received        : {self.lengths.max()}"
            )

        # ====================================================
        # 10. Vérification NaN / Inf
        # ====================================================

        if not np.isfinite(self.sequences).all():

            raise ValueError(
                "\nSequences contain NaN or Inf values."
            )

        if not np.isfinite(self.lengths).all():

            raise ValueError(
                "\nLengths contain NaN or Inf values."
            )

        if not np.isfinite(self.mask).all():

            raise ValueError(
                "\nMask contains NaN or Inf values."
            )

        # ====================================================
        # 11. Vérification du MASK
        # ====================================================

        unique_mask_values = np.unique(self.mask)

        if not np.isin(
            unique_mask_values,
            [0.0, 1.0]
        ).all():

            raise ValueError(
                "\nMask must contain only 0 and 1.\n"
                f"Received values : {unique_mask_values}"
            )

        # ====================================================
        # 12. Vérification cohérence LENGTH / MASK
        # ====================================================

        for i, length in enumerate(self.lengths):

            expected_mask = np.zeros(
                sequence_length,
                dtype=np.float32
            )

            expected_mask[:length] = 1.0

            if not np.array_equal(
                self.mask[i],
                expected_mask
            ):

                raise ValueError(
                    "\nInconsistent length/mask detected.\n"
                    f"Sequence index : {i}\n"
                    f"Length         : {length}\n"
                    f"Mask           : {self.mask[i]}"
                )

        # ====================================================
        # 13. Informations finales
        # ====================================================

        print(
            "\nDataset loaded successfully."
        )

        print(
            "Number of sequences :",
            len(self.sequences)
        )

        print(
            "Sequence length     :",
            self.sequences.shape[1]
        )

        print(
            "Number of features  :",
            self.sequences.shape[2]
        )

        print(
            "Mask shape          :",
            self.mask.shape
        )


    # ========================================================
    # LENGTH
    # ========================================================

    def __len__(self):

        return len(self.sequences)


    # ========================================================
    # GET ITEM
    # ========================================================

    def __getitem__(self, index):

        sequence = torch.tensor(
            self.sequences[index],
            dtype=torch.float32
        )

        length = torch.tensor(
            self.lengths[index],
            dtype=torch.long
        )

        mask = torch.tensor(
            self.mask[index],
            dtype=torch.float32
        )

        return sequence, length, mask


# ============================================================
# DATALOADER
# ============================================================

def create_dataloader(
    shuffle=True,
    drop_last=False
):

    dataset = TimeGANDataset()

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        drop_last=drop_last
    )

    print(
        "\nDataLoader created."
    )

    print(
        "Batch size :",
        BATCH_SIZE
    )

    print(
        "Number of batches :",
        len(dataloader)
    )

    return dataloader


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print(
        "\n"
        + "=" * 60
    )

    print(
        "             TIMEGAN DATASET TEST"
    )

    print(
        "=" * 60
    )

    dataloader = create_dataloader()

    # ========================================================
    # Premier batch
    # ========================================================

    sequences, lengths, masks = next(
        iter(dataloader)
    )

    print(
        "\n========== FIRST BATCH =========="
    )

    print(
        "Sequences :",
        sequences.shape
    )

    print(
        "Lengths   :",
        lengths.shape
    )

    print(
        "Masks     :",
        masks.shape
    )

    # ========================================================
    # Dtypes
    # ========================================================

    print(
        "\nSequence dtype :",
        sequences.dtype
    )

    print(
        "Length dtype   :",
        lengths.dtype
    )

    print(
        "Mask dtype     :",
        masks.dtype
    )

    # ========================================================
    # Valeurs
    # ========================================================

    print(
        "\nSequence min :",
        sequences.min().item()
    )

    print(
        "Sequence max :",
        sequences.max().item()
    )

    print(
        "\nUnique mask values :",
        torch.unique(masks)
    )

    print(
        "\nLengths:"
    )

    print(lengths)

    # ========================================================
    # Test dimensions
    # ========================================================

    assert sequences.ndim == 3

    assert sequences.shape[2] == INPUT_DIM

    assert sequences.shape[2] == 68

    assert lengths.ndim == 1

    assert masks.ndim == 2

    assert masks.shape[0] == sequences.shape[0]

    assert masks.shape[1] == sequences.shape[1]

    print(
        "\nAll dataset checks passed."
    )

    print(
        "\nDataset test finished."
    )
