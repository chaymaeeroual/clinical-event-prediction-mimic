import numpy as np

from config import ID_COLUMNS


class SequenceBuilder:

    def __init__(self, feature_columns):

        self.feature_columns = list(feature_columns)

        # -------------------------------------------------
        # Vérification : les IDs ne sont jamais des features
        # -------------------------------------------------

        forbidden = [
            column
            for column in ID_COLUMNS
            if column in self.feature_columns
        ]

        if forbidden:
            raise ValueError(
                "Les colonnes ID ne doivent pas être utilisées "
                f"comme features TimeGAN : {forbidden}"
            )

    # =====================================================
    # BUILD
    # =====================================================

    def build(self, dataframe):

        dataframe = dataframe.copy()

        print("\n" + "-" * 70)
        print("SEQUENCE BUILDER : COLUMN CHECK")
        print("-" * 70)

        # -------------------------------------------------
        # 1. Vérification IDs
        # -------------------------------------------------

        missing_ids = [
            col
            for col in ID_COLUMNS
            if col not in dataframe.columns
        ]

        if missing_ids:
            raise KeyError(
                f"Colonnes ID manquantes : {missing_ids}"
            )

        print(f"✓ IDs présents : {ID_COLUMNS}")

        # -------------------------------------------------
        # 2. Vérification clinical_event_time
        # -------------------------------------------------

        if "clinical_event_time" not in dataframe.columns:

            raise KeyError(
                "La colonne 'clinical_event_time' est obligatoire."
            )

        print("✓ clinical_event_time présente")

        # -------------------------------------------------
        # 3. Vérification des colonnes temporelles
        # -------------------------------------------------

        time_columns = [
            "prescription_starttime",
            "prescription_stoptime",
            "first_administration_time",
            "last_administration_time",
            "lab_time",
            "clinical_event_time",
            "hcpcs_time"
        ]

        missing_time = [
            col
            for col in time_columns
            if col not in dataframe.columns
        ]

        if missing_time:

            raise KeyError(
                f"Colonnes temporelles manquantes : {missing_time}"
            )

        print(
            f"✓ {len(time_columns)} colonnes temporelles présentes."
        )

        # -------------------------------------------------
        # 4. Vérification features
        # -------------------------------------------------

        missing_features = [
            col
            for col in self.feature_columns
            if col not in dataframe.columns
        ]

        if missing_features:

            raise KeyError(
                "Features TimeGAN manquantes : "
                f"{missing_features}"
            )

        print(
            f"✓ Toutes les {len(self.feature_columns)} "
            "features TimeGAN sont présentes."
        )

        # -------------------------------------------------
        # 5. Vérification nombre total colonnes
        # -------------------------------------------------

        expected_columns = (
            len(ID_COLUMNS)
            + len(self.feature_columns)
        )

        print(
            f"\nDataFrame shape : {dataframe.shape}"
        )

        print(
            f"Nombre total colonnes : {len(dataframe.columns)}"
        )

        print(
            f"Nombre IDs : {len(ID_COLUMNS)}"
        )

        print(
            f"Nombre features TimeGAN : "
            f"{len(self.feature_columns)}"
        )

        print(
            f"Total attendu : {expected_columns}"
        )

        if len(dataframe.columns) != expected_columns:

            print(
                "⚠ Attention : le DataFrame contient "
                f"{len(dataframe.columns)} colonnes alors que "
                f"{expected_columns} sont attendues."
            )

        # -------------------------------------------------
        # 6. Vérification numérique
        # -------------------------------------------------

        non_numeric = []

        for column in self.feature_columns:

            if not np.issubdtype(
                dataframe[column].dtype,
                np.number
            ):
                non_numeric.append(column)

        if non_numeric:

            raise TypeError(
                "Certaines features TimeGAN ne sont pas numériques : "
                f"{non_numeric}"
            )

        print(
            "✓ Toutes les features TimeGAN sont numériques."
        )

        # -------------------------------------------------
        # 7. Vérification NaN
        # -------------------------------------------------

        nan_count = (
            dataframe[self.feature_columns]
            .isna()
            .sum()
            .sum()
        )

        if nan_count > 0:

            raise ValueError(
                f"{nan_count} NaN détectés dans les features."
            )

        print(
            "✓ Aucune valeur NaN dans les features."
        )

        # -------------------------------------------------
        # 8. Vérification Inf
        # -------------------------------------------------

        values = dataframe[
            self.feature_columns
        ].to_numpy(dtype=np.float32)

        if not np.isfinite(values).all():

            raise ValueError(
                "Des valeurs Inf ou -Inf sont présentes "
                "dans les features."
            )

        print(
            "✓ Aucune valeur Inf."
        )

        # -------------------------------------------------
        # 9. Tri chronologique
        # -------------------------------------------------

        print("\nTri par :")
        print("  subject_id")
        print("  hadm_id")
        print("  clinical_event_time")

        dataframe = dataframe.sort_values(
            by=[
                "subject_id",
                "hadm_id",
                "clinical_event_time"
            ]
        ).reset_index(drop=True)

        # -------------------------------------------------
        # 10. Construction des séquences
        # -------------------------------------------------

        sequences = []

        sequence_ids = []

        grouped = dataframe.groupby(
            ID_COLUMNS,
            sort=False
        )

        for patient_id, group in grouped:

            # IMPORTANT :
            # On prend EXACTEMENT les 68 features.
            #
            # Les IDs servent uniquement au groupement.
            # Aucune colonne n'est supprimée du CSV original.
            #
            # Les 68 features, y compris les 7 dates déjà
            # transformées en numérique, sont conservées.

            sequence = group[
                self.feature_columns
            ].to_numpy(
                dtype=np.float32
            )

            # Toujours numpy.ndarray
            sequence = np.asarray(
                sequence,
                dtype=np.float32
            )

            # Vérification
            if sequence.ndim != 2:

                raise ValueError(
                    f"Séquence invalide pour {patient_id}. "
                    f"Shape={sequence.shape}"
                )

            if sequence.shape[1] != len(
                self.feature_columns
            ):

                raise ValueError(
                    f"Nombre de features incorrect pour "
                    f"{patient_id} : "
                    f"{sequence.shape[1]} au lieu de "
                    f"{len(self.feature_columns)}"
                )

            sequences.append(sequence)

            # Garder les IDs séparément
            sequence_ids.append(
                patient_id
            )

        # -------------------------------------------------
        # 11. Résultats
        # -------------------------------------------------

        print(
            f"\nNombre de séquences : "
            f"{len(sequences)}"
        )

        print(
            f"Nombre de features : "
            f"{len(self.feature_columns)}"
        )

        if len(sequences) > 0:

            print(
                f"Shape première séquence : "
                f"{sequences[0].shape}"
            )

            print(
                f"Shape dernière séquence : "
                f"{sequences[-1].shape}"
            )

        # -------------------------------------------------
        # 12. Vérification finale
        # -------------------------------------------------

        for sequence in sequences:

            if not isinstance(
                sequence,
                np.ndarray
            ):

                raise TypeError(
                    "Une séquence n'est pas un "
                    "numpy.ndarray."
                )

            if sequence.shape[1] != len(
                self.feature_columns
            ):

                raise ValueError(
                    "Toutes les séquences doivent avoir "
                    f"{len(self.feature_columns)} features."
                )

        print(
            f"\n✓ Toutes les séquences ont "
            f"{len(self.feature_columns)} features."
        )

        # -------------------------------------------------
        # IMPORTANT
        # -------------------------------------------------
        #
        # On retourne SEULEMENT la liste des séquences.
        #
        # Les IDs sont conservés séparément dans :
        # self.sequence_ids
        #
        # -------------------------------------------------

        self.sequence_ids = sequence_ids

        return sequences

    # =====================================================
    # GET SEQUENCE IDS
    # =====================================================

    def get_sequence_ids(self):

        if not hasattr(
            self,
            "sequence_ids"
        ):

            raise ValueError(
                "Les séquences n'ont pas encore été construites."
            )

        return self.sequence_ids

    # =====================================================
    # GET SEQUENCE LENGTHS
    # =====================================================

    def get_sequence_lengths(
        self,
        sequences
    ):

        if not isinstance(
            sequences,
            list
        ):

            raise TypeError(
                "get_sequence_lengths() attend "
                "une liste de séquences."
            )

        return [
            sequence.shape[0]
            for sequence in sequences
        ]

    # =====================================================
    # FILTER MIN LENGTH
    # =====================================================

    def filter_min_length(
        self,
        sequences,
        min_length=2
    ):

        before = len(sequences)

        filtered = [
            sequence
            for sequence in sequences
            if sequence.shape[0] >= min_length
        ]

        print(
            f"\nSéquences avant filtrage : {before}"
        )

        print(
            f"Séquences après filtrage : "
            f"{len(filtered)}"
        )

        return filtered

    # =====================================================
    # SUMMARY
    # =====================================================

    def summary(
        self,
        sequences
    ):

        print("\n")
        print("=" * 70)
        print("SEQUENCE BUILDER SUMMARY")
        print("=" * 70)

        # -------------------------------------------------
        # Vérification du type
        # -------------------------------------------------

        if not isinstance(
            sequences,
            list
        ):

            raise TypeError(
                "summary() attend une liste de séquences."
            )

        # -------------------------------------------------
        # Vérification numpy
        # -------------------------------------------------

        for i, sequence in enumerate(
            sequences
        ):

            if not isinstance(
                sequence,
                np.ndarray
            ):

                raise TypeError(
                    f"La séquence {i} n'est pas un "
                    "numpy.ndarray."
                )

        # -------------------------------------------------
        # Nombre de séquences
        # -------------------------------------------------

        print(
            f"Nombre de séquences : "
            f"{len(sequences)}"
        )

        print(
            f"Nombre de features : "
            f"{len(self.feature_columns)}"
        )

        if len(sequences) == 0:

            print(
                "\nAucune séquence disponible."
            )

            return

        # -------------------------------------------------
        # Vérification shapes
        # -------------------------------------------------

        for i, sequence in enumerate(
            sequences
        ):

            if sequence.ndim != 2:

                raise ValueError(
                    f"Séquence {i} invalide : "
                    f"ndim={sequence.ndim}"
                )

            if sequence.shape[1] != len(
                self.feature_columns
            ):

                raise ValueError(
                    f"Séquence {i} : "
                    f"{sequence.shape[1]} features "
                    f"au lieu de "
                    f"{len(self.feature_columns)}."
                )

        # -------------------------------------------------
        # Longueurs
        # -------------------------------------------------

        lengths = [
            sequence.shape[0]
            for sequence in sequences
        ]

        print(
            f"Min length    : "
            f"{min(lengths)}"
        )

        print(
            f"Max length    : "
            f"{max(lengths)}"
        )

        print(
            f"Mean length   : "
            f"{np.mean(lengths):.2f}"
        )

        print(
            f"Median length : "
            f"{np.median(lengths):.2f}"
        )

        # -------------------------------------------------
        # Distribution
        # -------------------------------------------------

        unique_lengths, counts = np.unique(
            lengths,
            return_counts=True
        )

        print(
            "\nDistribution des longueurs :"
        )

        for length, count in zip(
            unique_lengths,
            counts
        ):

            print(
                f"  longueur {length:3d} "
                f": {count:4d} séquences"
            )

        print(
            "\n✓ Toutes les séquences sont valides."
        )

        print(
            f"✓ Chaque séquence contient "
            f"{len(self.feature_columns)} features."
        )

    # =====================================================
    # INFO
    # =====================================================

    def info(self):

        print("\n" + "=" * 70)
        print("SEQUENCE BUILDER INFO")
        print("=" * 70)

        print(
            f"Nombre de features : "
            f"{len(self.feature_columns)}"
        )

        print(
            "\nFeatures utilisées :"
        )

        for i, column in enumerate(
            self.feature_columns
        ):

            print(
                f"  {i:03d} | {column}"
            )