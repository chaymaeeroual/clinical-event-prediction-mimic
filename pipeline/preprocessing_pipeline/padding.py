import numpy as np


class SequencePadder:

    def __init__(
        self,
        max_length=None,
        padding_value=0.0
    ):

        self.max_length = max_length

        self.padding_value = padding_value

    # =====================================================
    # FIT
    # =====================================================

    def fit(self, sequences):

        if len(sequences) == 0:

            raise ValueError(
                "Aucune séquence fournie."
            )

        lengths = np.array(
            [
                len(sequence)
                for sequence in sequences
            ]
        )

        # -------------------------------------------------
        # Nombre de features
        # -------------------------------------------------

        feature_dimensions = {
            sequence.shape[1]
            for sequence in sequences
        }

        if len(feature_dimensions) != 1:

            raise ValueError(
                "Les séquences ne possèdent pas "
                "toutes le même nombre de features."
            )

        self.n_features = next(
            iter(feature_dimensions)
        )

        # -------------------------------------------------
        # Max length
        # -------------------------------------------------

        if self.max_length is None:

            self.max_length = int(
                lengths.max()
            )

        print(
            "\n========== SEQUENCE PADDING : FIT =========="
        )

        print(
            f"Nombre de séquences : "
            f"{len(sequences)}"
        )

        print(
            f"Nombre de features : "
            f"{self.n_features}"
        )

        print(
            f"Longueur maximale : "
            f"{self.max_length}"
        )

        print(
            f"Longueur moyenne : "
            f"{lengths.mean():.2f}"
        )

        return self

    # =====================================================
    # TRANSFORM
    # =====================================================

    def transform(self, sequences):

        if self.max_length is None:

            raise ValueError(
                "Le padder n'est pas fit."
            )

        if len(sequences) == 0:

            raise ValueError(
                "Aucune séquence à transformer."
            )

        # -------------------------------------------------
        # Vérifier dimensions
        # -------------------------------------------------

        for sequence in sequences:

            if sequence.shape[1] != self.n_features:

                raise ValueError(
                    "Nombre de features différent "
                    "entre les séquences."
                )

        n_sequences = len(sequences)

        # -------------------------------------------------
        # Tensor
        # -------------------------------------------------

        padded = np.full(
            (
                n_sequences,
                self.max_length,
                self.n_features
            ),
            self.padding_value,
            dtype=np.float32
        )

        # -------------------------------------------------
        # Mask
        # -------------------------------------------------

        mask = np.zeros(
            (
                n_sequences,
                self.max_length
            ),
            dtype=np.float32
        )

        # -------------------------------------------------
        # Remplissage
        # -------------------------------------------------

        for i, sequence in enumerate(
            sequences
        ):

            sequence_length = len(
                sequence
            )

            # Si trop longue
            if sequence_length > self.max_length:

                sequence = sequence[
                    :self.max_length
                ]

                sequence_length = (
                    self.max_length
                )

            padded[
                i,
                :sequence_length,
                :
            ] = sequence

            mask[
                i,
                :sequence_length
            ] = 1.0

        # -------------------------------------------------
        # Vérification
        # -------------------------------------------------

        if not np.isfinite(
            padded
        ).all():

            raise ValueError(
                "Le tensor padded contient "
                "NaN ou Inf."
            )

        print(
            f"\nShape après padding : "
            f"{padded.shape}"
        )

        print(
            f"Shape du mask : "
            f"{mask.shape}"
        )

        return padded, mask

    # =====================================================
    # FIT TRANSFORM
    # =====================================================

    def fit_transform(
        self,
        sequences
    ):

        self.fit(
            sequences
        )

        return self.transform(
            sequences
        )

    # =====================================================
    # SUMMARY
    # =====================================================

    def summary(
        self,
        padded,
        mask
    ):

        print(
            "\n========== PADDING SUMMARY =========="
        )

        print(
            f"Tensor shape : "
            f"{padded.shape}"
        )

        print(
            f"Mask shape : "
            f"{mask.shape}"
        )

        total_positions = mask.size

        real_positions = np.sum(
            mask
        )

        padded_positions = (
            total_positions
            - real_positions
        )

        padding_rate = (
            padded_positions
            / total_positions
        )

        print(
            f"Positions réelles : "
            f"{int(real_positions)}"
        )

        print(
            f"Positions padding : "
            f"{int(padded_positions)}"
        )

        print(
            f"Taux de padding : "
            f"{padding_rate:.2%}"
        )