
from pathlib import Path

import numpy as np
import pandas as pd

from sequence_builder import SequenceBuilder
from padding import SequencePadder

from config import (
    ID_COLUMNS,
    TIME_COLUMNS
)


# =========================================================
# PATHS
# =========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "artifacts"
OUTPUT_DIR = BASE_DIR / "artifacts"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_FILE = INPUT_DIR / "train_encoded_scaled.csv"


class PreprocessingPipeline:

    def __init__(self):

        print("\nInitializing preprocessing...")

        self.sequence_builder = None
        self.padder = None

        self.feature_columns = None

        self.train = None

        self.sequences = None
        self.padded_sequences = None
        self.mask = None

        self.sequence_ids = None

    # =====================================================
    # 1. LOAD TRAIN
    # =====================================================

    def load_train(self):

        print("\n" + "=" * 70)
        print("       TRAIN DATA PREPROCESSING")
        print("=" * 70)

        print("\n========== 1. LOADING TRAIN ==========")

        if not TRAIN_FILE.exists():

            raise FileNotFoundError(
                f"\nFichier introuvable :\n{TRAIN_FILE}"
            )

        train = pd.read_csv(
            TRAIN_FILE
        )

        print(
            f"Train shape : {train.shape}"
        )

        print(
            f"Nombre total colonnes : "
            f"{len(train.columns)}"
        )

        self.train = train

        return train

    # =====================================================
    # 2. MISSING VALUES
    # =====================================================

    def check_and_fix_missing_values(
        self,
        dataframe
    ):

        print(
            "\n" + "-" * 70
        )

        print(
            "MISSING VALUES CHECK"
        )

        print(
            "-" * 70
        )

        dataframe = dataframe.copy()

        # -------------------------------------------------
        # Nombre total de NaN
        # -------------------------------------------------

        total_nan = int(
            dataframe.isna().sum().sum()
        )

        if total_nan == 0:

            print(
                "✓ Aucun NaN détecté."
            )

            return dataframe

        print(
            f"❌ Nombre TOTAL de NaN : "
            f"{total_nan}"
        )

        # -------------------------------------------------
        # Colonnes concernées
        # -------------------------------------------------

        missing_counts = (
            dataframe.isna()
            .sum()
        )

        missing_counts = (
            missing_counts[
                missing_counts > 0
            ]
            .sort_values(
                ascending=False
            )
        )

        print(
            f"❌ Colonnes contenant des NaN : "
            f"{len(missing_counts)}"
        )

        print(
            "\nDétail par colonne :"
        )

        for column, count in missing_counts.items():

            percentage = (
                count /
                len(dataframe)
                * 100
            )

            print(
                f"   {column:35s} | "
                f"{count:5d} NaN | "
                f"{percentage:6.2f}%"
            )

        # =================================================
        # STRATEGIE DE REMPLACEMENT
        # =================================================

        print(
            "\n========== NaN TREATMENT =========="
        )

        # -------------------------------------------------
        # Colonnes temporelles
        # -------------------------------------------------
        #
        # Les dates ont déjà été converties en secondes
        # dans normalize.py.
        #
        # On ne supprime PAS ces colonnes.
        #
        # NaN = absence d'événement correspondant.
        #
        # -1 est utilisé comme valeur sentinelle.
        #
        # Pourquoi -1 ?
        #
        # Une date réelle convertie en epoch est positive
        # dans ce dataset.
        #
        # 0 correspondrait à 1970-01-01.
        #
        # -1 permet donc de distinguer :
        #
        #     vraie valeur temporelle
        #             ≠
        #     date absente
        #
        # -------------------------------------------------

        temporal_columns_present = [
            column
            for column in TIME_COLUMNS
            if column in dataframe.columns
        ]

        print(
            "\nColonnes temporelles avec NaN :"
        )

        for column in temporal_columns_present:

            count = int(
                dataframe[column].isna().sum()
            )

            if count > 0:

                dataframe[column] = (
                    dataframe[column]
                    .fillna(-1.0)
                )

                print(
                    f"✓ {column:35s} "
                    f"{count:5d} NaN → -1.0"
                )

        # -------------------------------------------------
        # Autres colonnes numériques
        # -------------------------------------------------

        remaining_nan = (
            dataframe.isna()
            .sum()
        )

        remaining_nan = (
            remaining_nan[
                remaining_nan > 0
            ]
        )

        if len(remaining_nan) > 0:

            print(
                "\nAutres colonnes contenant encore "
                "des NaN :"
            )

            for column, count in remaining_nan.items():

                print(
                    f"   {column:35s} | "
                    f"{int(count):5d} NaN"
                )

            # Toutes les features doivent être numériques.
            #
            # Pour les autres variables numériques,
            # médiane de la colonne.
            #
            for column in remaining_nan.index:

                if column in ID_COLUMNS:

                    raise ValueError(
                        f"Un ID contient des NaN : "
                        f"{column}"
                    )

                if pd.api.types.is_numeric_dtype(
                    dataframe[column]
                ):

                    median_value = (
                        dataframe[column]
                        .median()
                    )

                    if pd.isna(median_value):

                        raise ValueError(
                            f"Impossible de calculer "
                            f"la médiane de {column}."
                        )

                    dataframe[column] = (
                        dataframe[column]
                        .fillna(median_value)
                    )

                    print(
                        f"✓ {column:35s} "
                        f"NaN → médiane "
                        f"({median_value:.6f})"
                    )

                else:

                    raise TypeError(
                        f"La colonne {column} "
                        f"contient des NaN mais "
                        f"n'est pas numérique."
                    )

        # =================================================
        # VERIFICATION FINALE NaN
        # =================================================

        final_nan = int(
            dataframe.isna().sum().sum()
        )

        print(
            "\n========== MISSING VALUES AFTER TREATMENT =========="
        )

        if final_nan > 0:

            raise ValueError(
                f"Il reste {final_nan} NaN "
                f"après traitement."
            )

        print(
            "✓ Aucun NaN après traitement."
        )

        return dataframe

    # =====================================================
    # 3. INPUT COLUMN CHECK
    # =====================================================

    def check_input_columns(
        self,
        dataframe
    ):

        print(
            "\n========== 2. INPUT COLUMN CHECK =========="
        )

        print(
            f"Shape : {dataframe.shape}"
        )

        # -------------------------------------------------
        # IDs
        # -------------------------------------------------

        missing_ids = [
            column
            for column in ID_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_ids:

            raise ValueError(
                f"IDs manquants : {missing_ids}"
            )

        print(
            f"\n✓ IDs présents : {ID_COLUMNS}"
        )

        # -------------------------------------------------
        # Features
        # -------------------------------------------------
        #
        # IMPORTANT :
        #
        # On prend TOUTES les colonnes sauf les IDs.
        #
        # PAS NUMERICAL_COLUMNS
        # PAS BINARY_COLUMNS
        # PAS CATEGORICAL_COLUMNS
        #
        # Ainsi les 7 colonnes temporelles restent
        # des features TimeGAN.
        #
        # Exemple :
        #
        # 70 colonnes
        # - 2 IDs
        # = 68 features
        #
        # -------------------------------------------------

        feature_columns = [
            column
            for column in dataframe.columns
            if column not in ID_COLUMNS
        ]

        self.feature_columns = feature_columns

        print(
            f"✓ Colonnes totales : "
            f"{len(dataframe.columns)}"
        )

        print(
            f"✓ IDs : "
            f"{len(ID_COLUMNS)}"
        )

        print(
            f"✓ Features TimeGAN : "
            f"{len(feature_columns)}"
        )

        print(
            "\nListe des features TimeGAN :"
        )

        for index, column in enumerate(
            feature_columns
        ):

            print(
                f"  {index:03d} | {column}"
            )

        # -------------------------------------------------
        # Vérification dates
        # -------------------------------------------------

        missing_times = [
            column
            for column in TIME_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_times:

            raise ValueError(
                "\nColonnes temporelles manquantes :\n"
                f"{missing_times}"
            )

        print(
            f"\n✓ Les {len(TIME_COLUMNS)} "
            f"colonnes temporelles sont présentes."
        )

        # -------------------------------------------------
        # Numeric check
        # -------------------------------------------------

        non_numeric = dataframe[
            feature_columns
        ].select_dtypes(
            exclude=[np.number]
        )

        if len(non_numeric.columns) > 0:

            print(
                "\n❌ Colonnes non numériques :"
            )

            for column in non_numeric.columns:

                print(
                    f"   {column}"
                )

            raise TypeError(
                "Toutes les features TimeGAN "
                "doivent être numériques."
            )

        print(
            f"✓ Les {len(feature_columns)} "
            f"features sont numériques."
        )

        # -------------------------------------------------
        # Shape cohérente
        # -------------------------------------------------

        expected_features = (
            len(dataframe.columns)
            - len(ID_COLUMNS)
        )

        if len(feature_columns) != expected_features:

            raise ValueError(
                "Erreur dans le nombre de features."
            )

        print(
            "\n✓ Vérification des colonnes terminée."
        )

        return dataframe

    # =====================================================
    # 4. FINITE CHECK
    # =====================================================

    def check_finite(
        self,
        dataframe
    ):

        print(
            "\n========== FINITE CHECK =========="
        )

        values = dataframe[
            self.feature_columns
        ].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(values).all():

            invalid_mask = (
                ~np.isfinite(values)
            )

            invalid_count = int(
                invalid_mask.sum()
            )

            print(
                f"❌ Valeurs invalides : "
                f"{invalid_count}"
            )

            raise ValueError(
                "NaN ou Inf détecté dans "
                "les features TimeGAN."
            )

        print(
            "✓ Aucun NaN / Inf dans les features."
        )

    # =====================================================
    # 5. SEQUENCE BUILDING
    # =====================================================

    def build_sequences(
        self,
        dataframe
    ):

        print(
            "\n========== 3. SEQUENCE BUILDING =========="
        )

        self.sequence_builder = SequenceBuilder(
            self.feature_columns
        )

        sequences = (
            self.sequence_builder.build(
                dataframe
            )
        )

        self.sequence_builder.summary(
            sequences
        )

        self.sequences = sequences

        # -------------------------------------------------
        # Vérification dimensions
        # -------------------------------------------------

        if len(sequences) == 0:

            raise ValueError(
                "Aucune séquence construite."
            )

        for index, sequence in enumerate(
            sequences
        ):

            if sequence.shape[1] != len(
                self.feature_columns
            ):

                raise ValueError(
                    f"Séquence {index} possède "
                    f"{sequence.shape[1]} features "
                    f"au lieu de "
                    f"{len(self.feature_columns)}."
                )

        print(
            "\n✓ Toutes les séquences ont "
            f"{len(self.feature_columns)} features."
        )

        return sequences

    # =====================================================
    # 6. PADDING
    # =====================================================

    def pad_sequences(
        self,
        sequences
    ):

        print(
            "\n========== 4. PADDING =========="
        )

        self.padder = SequencePadder(
            max_length=None,
            padding_value=0.0
        )

        padded, mask = (
            self.padder.fit_transform(
                sequences
            )
        )

        self.padder.summary(
            padded,
            mask
        )

        return padded, mask

    # =====================================================
    # 7. SEQUENCE IDS
    # =====================================================

    def build_sequence_ids(
        self,
        dataframe
    ):

        print(
            "\n========== BUILDING SEQUENCE IDS =========="
        )

        sorted_df = dataframe.sort_values(
            ID_COLUMNS + [
                "clinical_event_time"
            ]
        )

        sequence_ids = (
            sorted_df[
                ID_COLUMNS
            ]
            .drop_duplicates(
                subset=ID_COLUMNS
            )
            .reset_index(
                drop=True
            )
        )

        print(
            f"✓ Nombre de séquences / groupes : "
            f"{len(sequence_ids)}"
        )

        return sequence_ids

    # =====================================================
    # 8. FINAL CHECK
    # =====================================================

    def final_check(
        self,
        dataframe,
        padded,
        mask,
        sequence_ids
    ):

        print(
            "\n========== 5. FINAL CHECK =========="
        )

        n_sequences = (
            padded.shape[0]
        )

        max_length = (
            padded.shape[1]
        )

        n_features = (
            padded.shape[2]
        )

        # -------------------------------------------------
        # Features
        # -------------------------------------------------

        print(
            f"Input CSV              : "
            f"{dataframe.shape}"
        )

        print(
            f"Nombre total colonnes  : "
            f"{len(dataframe.columns)}"
        )

        print(
            f"Nombre IDs             : "
            f"{len(ID_COLUMNS)}"
        )

        print(
            f"Features TimeGAN       : "
            f"{n_features}"
        )

        print(
            f"Nombre séquences       : "
            f"{n_sequences}"
        )

        print(
            f"Max sequence length    : "
            f"{max_length}"
        )

        print(
            f"Mask shape             : "
            f"{mask.shape}"
        )

        # -------------------------------------------------
        # Expected
        # -------------------------------------------------

        expected_features = (
            len(dataframe.columns)
            - len(ID_COLUMNS)
        )

        if n_features != expected_features:

            raise ValueError(
                "\nERREUR DIMENSION FEATURES\n"
                f"Tensor : {n_features}\n"
                f"CSV - IDs : {expected_features}"
            )

        print(
            "\n✓ Toutes les features du CSV "
            "sont conservées dans les séquences."
        )

        # -------------------------------------------------
        # IDs
        # -------------------------------------------------

        if len(sequence_ids) != n_sequences:

            raise ValueError(
                "Le nombre de IDs ne correspond "
                "pas au nombre de séquences."
            )

        print(
            "✓ Nombre de séquences / IDs cohérent."
        )

        # -------------------------------------------------
        # Mask
        # -------------------------------------------------

        if mask.shape != (
            n_sequences,
            max_length
        ):

            raise ValueError(
                "Shape du mask incorrecte."
            )

        print(
            "✓ Shape du mask correcte."
        )

        # -------------------------------------------------
        # Tensor
        # -------------------------------------------------

        if not np.issubdtype(
            padded.dtype,
            np.number
        ):

            raise TypeError(
                "Le tensor n'est pas numérique."
            )

        if not np.isfinite(
            padded
        ).all():

            raise ValueError(
                "NaN / Inf dans le tensor final."
            )

        print(
            "✓ Tensor numérique et fini."
        )

    # =====================================================
    # 9. SAVE
    # =====================================================

    def save_results(
        self,
        padded,
        mask,
        sequence_ids
    ):

        print(
            "\n========== 6. SAVING =========="
        )

        sequence_path = (
            OUTPUT_DIR /
            "train_sequences.npy"
        )

        mask_path = (
            OUTPUT_DIR /
            "train_mask.npy"
        )

        ids_path = (
            OUTPUT_DIR /
            "train_sequence_ids.csv"
        )

        np.save(
            sequence_path,
            padded
        )

        np.save(
            mask_path,
            mask
        )

        sequence_ids.to_csv(
            ids_path,
            index=False
        )

        print(
            f"✓ {sequence_path}"
        )

        print(
            f"✓ {mask_path}"
        )

        print(
            f"✓ {ids_path}"
        )

    # =====================================================
    # RUN
    # =====================================================

    def run(self):

        # =================================================
        # LOAD
        # =================================================

        train = self.load_train()

        # =================================================
        # IMPORTANT :
        # TRAITER LES NaN AVANT LE CHECK FINITE
        # =================================================

        train = (
            self.check_and_fix_missing_values(
                train
            )
        )

        # =================================================
        # COLUMN CHECK
        # =================================================

        train = (
            self.check_input_columns(
                train
            )
        )

        # =================================================
        # FINITE
        # =================================================

        self.check_finite(
            train
        )

        # =================================================
        # SEQUENCES
        # =================================================

        sequences = (
            self.build_sequences(
                train
            )
        )

        # =================================================
        # IDS
        # =================================================

        sequence_ids = (
            self.build_sequence_ids(
                train
            )
        )

        self.sequence_ids = sequence_ids

        # =================================================
        # PADDING
        # =================================================

        padded, mask = (
            self.pad_sequences(
                sequences
            )
        )

        self.padded_sequences = padded
        self.mask = mask

        # =================================================
        # FINAL CHECK
        # =================================================

        self.final_check(
            train,
            padded,
            mask,
            sequence_ids
        )

        # =================================================
        # SAVE
        # =================================================

        self.save_results(
            padded,
            mask,
            sequence_ids
        )

        # =================================================
        # FINAL SUMMARY
        # =================================================

        print(
            "\n" + "=" * 70
        )

        print(
            "             FINAL PREPROCESSING SHAPE"
        )

        print(
            "=" * 70
        )

        print(
            f"Input CSV       : {train.shape}"
        )

        print(
            f"IDs             : {len(ID_COLUMNS)}"
        )

        print(
            f"Features        : {len(self.feature_columns)}"
        )

        print(
            f"Sequences       : {padded.shape[0]}"
        )

        print(
            f"Padded tensor   : {padded.shape}"
        )

        print(
            f"Mask            : {mask.shape}"
        )

        print(
            "\n✓ PREPROCESSING TERMINÉ."
        )

        print(
            "✓ Les IDs servent uniquement "
            "à identifier les séquences."
        )

        print(
            "✓ Aucune feature du CSV n'a été supprimée."
        )

        print(
            "✓ Les 7 colonnes temporelles sont "
            "conservées comme features TimeGAN."
        )

        return {
            "train": train,
            "sequences": sequences,
            "padded_sequences": padded,
            "mask": mask,
            "sequence_ids": sequence_ids,
            "feature_columns": self.feature_columns
        }


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    pipeline = PreprocessingPipeline()

    result = pipeline.run()
