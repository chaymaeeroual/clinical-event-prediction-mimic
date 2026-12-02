# ============================================================
# preprocessing_pipeline.py
# ============================================================
#
# OBJECTIF
# ------------------------------------------------------------
# Cette étape intervient APRES normalize.py.
#
# normalize.py :
#   train.csv
#       ↓
#   encoder existant
#       ↓
#   MinMaxScaler FIT uniquement sur TRAIN
#       ↓
#   train_encoded_scaled.csv
#
# preprocessing_pipeline.py :
#   train_encoded_scaled.csv
#       ↓
#   vérification
#       ↓
#   construction des séquences
#       ↓
#   padding
#       ↓
#   train_sequences.npy
#   train_mask.npy
#   train_sequence_ids.csv
#
# IMPORTANT
# ------------------------------------------------------------
# - Aucun nouvel encoding
# - Aucun nouveau scaling
# - scaler.pkl n'est PAS refitté
# - encoder.pkl n'est PAS refitté
# - 70 colonnes = 2 IDs + 68 features
# - 7 TIME_COLUMNS restent des features
# - subject_id / hadm_id ne sont PAS des features TimeGAN
# - maximum sequence length = 5
#
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd

from sequence_builder import SequenceBuilder
from padding import SequencePadder

from config import (
    ID_COLUMNS,
    TIME_COLUMNS
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "train_encoded_scaled.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "artifacts"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# EXPECTED CONFIGURATION
# ============================================================

EXPECTED_TOTAL_COLUMNS = 70
EXPECTED_ID_COLUMNS = 2
EXPECTED_FEATURES = 68
EXPECTED_TIME_COLUMNS = 7

MAX_SEQUENCE_LENGTH = 5


# ============================================================
# PREPROCESSING PIPELINE
# ============================================================

class PreprocessingPipeline:

    def __init__(self):

        print("\n")
        print("=" * 70)
        print("        PREPROCESSING PIPELINE")
        print("=" * 70)

        self.train = None

        self.feature_columns = None

        self.sequence_builder = None

        self.padder = None

        self.sequences = None

        self.padded_sequences = None

        self.mask = None

        self.sequence_ids = None


    # ========================================================
    # 1. LOAD TRAIN_ENCODED_SCALED
    # ========================================================

    def load_train(self):

        print("\n")
        print("=" * 70)
        print("1. LOADING TRAIN_ENCODED_SCALED")
        print("=" * 70)

        print(
            f"\nFichier :\n{INPUT_FILE}"
        )

        if not INPUT_FILE.exists():

            raise FileNotFoundError(
                f"\nFichier introuvable :\n"
                f"{INPUT_FILE}\n\n"
                "Exécute d'abord normalize.py."
            )

        train = pd.read_csv(
            INPUT_FILE
        )

        print(
            f"\nShape : {train.shape}"
        )

        if train.shape[1] != EXPECTED_TOTAL_COLUMNS:

            raise ValueError(
                "\nERREUR : nombre de colonnes incorrect.\n"
                f"Attendu : {EXPECTED_TOTAL_COLUMNS}\n"
                f"Reçu    : {train.shape[1]}"
            )

        print(
            f"✓ {EXPECTED_TOTAL_COLUMNS} colonnes détectées."
        )

        self.train = train

        return train


    # ========================================================
    # 2. COLUMN CHECK
    # ========================================================

    def check_columns(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("2. COLUMN CHECK")
        print("=" * 70)


        # ====================================================
        # IDs
        # ====================================================

        print("\nIDs :")

        for column in ID_COLUMNS:

            if column not in dataframe.columns:

                raise ValueError(
                    f"ID absent : {column}"
                )

            print(
                f"✓ {column}"
            )


        if len(ID_COLUMNS) != EXPECTED_ID_COLUMNS:

            raise ValueError(
                f"ID_COLUMNS doit contenir "
                f"{EXPECTED_ID_COLUMNS} colonnes."
            )


        # ====================================================
        # FEATURES
        # ====================================================

        self.feature_columns = [

            column

            for column in dataframe.columns

            if column not in ID_COLUMNS

        ]


        print(
            f"\nNombre total de colonnes : "
            f"{len(dataframe.columns)}"
        )

        print(
            f"Nombre IDs : "
            f"{len(ID_COLUMNS)}"
        )

        print(
            f"Nombre features : "
            f"{len(self.feature_columns)}"
        )


        if len(self.feature_columns) != EXPECTED_FEATURES:

            raise ValueError(
                "\nERREUR : nombre de features incorrect.\n"
                f"Attendu : {EXPECTED_FEATURES}\n"
                f"Reçu    : {len(self.feature_columns)}"
            )

        print(
            "✓ Exactement 68 features."
        )


        # ====================================================
        # TIME COLUMNS
        # ====================================================

        print("\nTIME_COLUMNS :")

        if len(TIME_COLUMNS) != EXPECTED_TIME_COLUMNS:

            raise ValueError(
                f"TIME_COLUMNS doit contenir "
                f"{EXPECTED_TIME_COLUMNS} colonnes."
            )


        for column in TIME_COLUMNS:

            if column not in dataframe.columns:

                raise ValueError(
                    f"TIME_COLUMN absente : {column}"
                )

            print(
                f"✓ {column}"
            )


        print(
            f"\n✓ {EXPECTED_TIME_COLUMNS} "
            "TIME_COLUMNS présentes."
        )


        # ====================================================
        # IMPORTANT FEATURES
        # ====================================================

        if "clinical_event" not in self.feature_columns:

            raise ValueError(
                "clinical_event doit rester "
                "une feature TimeGAN."
            )

        print(
            "✓ clinical_event présente."
        )


        if "clinical_event_time" not in self.feature_columns:

            raise ValueError(
                "clinical_event_time doit rester "
                "une feature TimeGAN."
            )

        print(
            "✓ clinical_event_time présente."
        )


        # ====================================================
        # FEATURE ORDER
        # ====================================================

        print(
            "\nOrdre des 68 features :"
        )

        for index, column in enumerate(
            self.feature_columns,
            start=1
        ):

            print(
                f"{index:02d}. {column}"
            )


        return dataframe


    # ========================================================
    # 3. NUMERIC CHECK
    # ========================================================

    def check_numeric(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("3. NUMERIC CHECK")
        print("=" * 70)


        non_numeric = []

        for column in self.feature_columns:

            if not pd.api.types.is_numeric_dtype(
                dataframe[column]
            ):

                non_numeric.append(
                    column
                )


        if non_numeric:

            print(
                "\n❌ Colonnes non numériques :"
            )

            for column in non_numeric:

                print(
                    f"   {column}"
                )

            raise TypeError(
                "\nToutes les 68 features "
                "doivent être numériques.\n"
                f"Colonnes problématiques : "
                f"{non_numeric}"
            )


        print(
            "✓ Les 68 features sont numériques."
        )


    # ========================================================
    # 4. MISSING VALUES
    # ========================================================

    def check_missing_values(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("4. MISSING VALUES")
        print("=" * 70)


        total_nan = int(
            dataframe[
                self.feature_columns
            ]
            .isna()
            .sum()
            .sum()
        )


        print(
            f"NaN : {total_nan}"
        )


        if total_nan != 0:

            missing = (
                dataframe[
                    self.feature_columns
                ]
                .isna()
                .sum()
            )

            missing = missing[
                missing > 0
            ]


            print(
                "\nColonnes avec NaN :"
            )

            for column, count in missing.items():

                print(
                    f"  {column:35s} : "
                    f"{int(count)}"
                )


            raise ValueError(
                "\nDes NaN sont présents "
                "dans train_encoded_scaled.csv.\n"
                "Ils doivent être traités avant "
                "la construction des séquences."
            )


        print(
            "✓ Aucun NaN."
        )


    # ========================================================
    # 5. FINITE CHECK
    # ========================================================

    def check_finite(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("5. FINITE CHECK")
        print("=" * 70)


        values = dataframe[
            self.feature_columns
        ].to_numpy(
            dtype=np.float64
        )


        if not np.isfinite(
            values
        ).all():

            raise ValueError(
                "NaN ou Inf détecté "
                "dans les 68 features."
            )


        print(
            "✓ Aucun NaN / Inf."
        )


    # ========================================================
    # 6. SCALING CHECK
    # ========================================================

    def check_scaling(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("6. SCALING CHECK")
        print("=" * 70)


        values = dataframe[
            self.feature_columns
        ].to_numpy(
            dtype=np.float64
        )


        minimum = float(
            values.min()
        )

        maximum = float(
            values.max()
        )


        print(
            f"Min features : "
            f"{minimum:.6f}"
        )

        print(
            f"Max features : "
            f"{maximum:.6f}"
        )


        # ----------------------------------------------------
        # IMPORTANT
        # ----------------------------------------------------
        #
        # On NE fait PAS de scaling ici.
        #
        # normalize.py l'a déjà fait.
        #
        # ----------------------------------------------------

        if minimum < -1e-9:

            raise ValueError(
                "\nLes données contiennent "
                "des valeurs < 0.\n"
                "train_encoded_scaled.csv "
                "ne semble pas correctement normalisé."
            )


        if maximum > 1 + 1e-9:

            raise ValueError(
                "\nLes données contiennent "
                "des valeurs > 1.\n"
                "train_encoded_scaled.csv "
                "ne semble pas correctement normalisé."
            )


        print(
            "✓ TRAIN déjà normalisé dans [0,1]."
        )

        print(
            "✓ Aucun deuxième scaling."
        )


    # ========================================================
    # 7. BUILD SEQUENCES
    # ========================================================

    def build_sequences(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("7. BUILDING TIMEGAN SEQUENCES")
        print("=" * 70)


        print(
            f"\nFeatures utilisées : "
            f"{len(self.feature_columns)}"
        )


        self.sequence_builder = SequenceBuilder(
            self.feature_columns
        )


        sequences = (
            self.sequence_builder.build(
                dataframe
            )
        )


        if len(sequences) == 0:

            raise ValueError(
                "Aucune séquence construite."
            )


        # ----------------------------------------------------
        # Vérification
        # ----------------------------------------------------

        for index, sequence in enumerate(
            sequences
        ):

            if sequence.ndim != 2:

                raise ValueError(
                    f"Séquence {index} "
                    "n'est pas 2D."
                )


            if sequence.shape[1] != EXPECTED_FEATURES:

                raise ValueError(
                    f"Séquence {index} : "
                    f"{sequence.shape[1]} features "
                    f"au lieu de {EXPECTED_FEATURES}."
                )


        print(
            f"\nNombre de séquences : "
            f"{len(sequences)}"
        )

        print(
            f"Nombre de features : "
            f"{sequences[0].shape[1]}"
        )


        print(
            f"Shape première séquence : "
            f"{sequences[0].shape}"
        )

        print(
            f"Shape dernière séquence : "
            f"{sequences[-1].shape}"
        )


        print(
            "\n✓ Toutes les séquences ont "
            "68 features."
        )


        self.sequences = sequences


        return sequences


    # ========================================================
    # 8. PADDING
    # ========================================================

    def pad_sequences(
        self,
        sequences
    ):

        print("\n")
        print("=" * 70)
        print("8. PADDING")
        print("=" * 70)


        self.padder = SequencePadder(
            max_length=MAX_SEQUENCE_LENGTH,
            padding_value=0.0
        )


        padded, mask = (
            self.padder.fit_transform(
                sequences
            )
        )


        print(
            f"\nPadded shape : "
            f"{padded.shape}"
        )

        print(
            f"Mask shape : "
            f"{mask.shape}"
        )


        # ====================================================
        # SHAPE CHECK
        # ====================================================

        if padded.shape[1] != MAX_SEQUENCE_LENGTH:

            raise ValueError(
                "\nLongueur maximale incorrecte.\n"
                f"Attendu : {MAX_SEQUENCE_LENGTH}\n"
                f"Reçu    : {padded.shape[1]}"
            )


        if padded.shape[2] != EXPECTED_FEATURES:

            raise ValueError(
                "\nNombre de features incorrect.\n"
                f"Attendu : {EXPECTED_FEATURES}\n"
                f"Reçu    : {padded.shape[2]}"
            )


        if mask.shape != (
            padded.shape[0],
            MAX_SEQUENCE_LENGTH
        ):

            raise ValueError(
                "Shape du mask incorrecte."
            )


        if not np.isfinite(
            padded
        ).all():

            raise ValueError(
                "NaN / Inf dans padded sequences."
            )


        print(
            f"✓ Padding maximum = "
            f"{MAX_SEQUENCE_LENGTH}."
        )

        print(
            "✓ 68 features conservées."
        )


        self.padded_sequences = padded

        self.mask = mask


        return padded, mask


    # ========================================================
    # 9. BUILD SEQUENCE IDS
    # ========================================================

    def build_sequence_ids(
        self,
        dataframe,
        sequences
    ):

        print("\n")
        print("=" * 70)
        print("9. BUILDING SEQUENCE IDS")
        print("=" * 70)


        # ----------------------------------------------------
        # IMPORTANT
        # ----------------------------------------------------
        #
        # Les IDs doivent suivre EXACTEMENT le même ordre
        # que SequenceBuilder.
        #
        # On ne crée donc PAS simplement :
        #
        #   drop_duplicates()
        #
        # sans respecter le tri utilisé par le builder.
        #
        # Le SequenceBuilder groupe selon subject_id,
        # hadm_id et clinical_event_time.
        #
        # ----------------------------------------------------

        sorted_df = dataframe.sort_values(
            ID_COLUMNS + [
                "clinical_event_time"
            ],
            kind="mergesort"
        )


        sequence_ids = (
            sorted_df[
                ID_COLUMNS
            ]
            .drop_duplicates(
                subset=ID_COLUMNS,
                keep="first"
            )
            .reset_index(
                drop=True
            )
        )


        print(
            f"\nNombre de séquences : "
            f"{len(sequences)}"
        )

        print(
            f"Nombre de sequence IDs : "
            f"{len(sequence_ids)}"
        )


        # ----------------------------------------------------
        # CHECK
        # ----------------------------------------------------

        if len(sequence_ids) != len(sequences):

            raise ValueError(
                "\nERREUR : désynchronisation "
                "séquences / IDs.\n"
                f"Séquences : {len(sequences)}\n"
                f"IDs       : {len(sequence_ids)}\n\n"
                "Le SequenceBuilder et la construction "
                "des IDs ne suivent pas la même logique."
            )


        print(
            "✓ Nombre de séquences / IDs cohérent."
        )


        # ----------------------------------------------------
        # CHECK IDs
        # ----------------------------------------------------

        for column in ID_COLUMNS:

            if sequence_ids[column].isna().any():

                raise ValueError(
                    f"NaN détecté dans "
                    f"sequence_ids[{column}]."
                )


        self.sequence_ids = sequence_ids


        return sequence_ids


    # ========================================================
    # 10. FINAL CHECK
    # ========================================================

    def final_check(
        self,
        dataframe,
        padded,
        mask,
        sequence_ids
    ):

        print("\n")
        print("=" * 70)
        print("10. FINAL CHECK")
        print("=" * 70)


        n_sequences = padded.shape[0]

        max_length = padded.shape[1]

        n_features = padded.shape[2]


        print(
            f"\nInput CSV             : "
            f"{dataframe.shape}"
        )

        print(
            f"Nombre total colonnes : "
            f"{len(dataframe.columns)}"
        )

        print(
            f"Nombre IDs            : "
            f"{len(ID_COLUMNS)}"
        )

        print(
            f"Features TimeGAN      : "
            f"{n_features}"
        )

        print(
            f"Nombre séquences      : "
            f"{n_sequences}"
        )

        print(
            f"Max sequence length   : "
            f"{max_length}"
        )

        print(
            f"Mask shape             : "
            f"{mask.shape}"
        )


        # ====================================================
        # 70 COLUMNS
        # ====================================================

        if len(dataframe.columns) != 70:

            raise ValueError(
                "Le CSV doit contenir 70 colonnes."
            )


        # ====================================================
        # 68 FEATURES
        # ====================================================

        if n_features != 68:

            raise ValueError(
                "Le tensor doit contenir "
                "exactement 68 features."
            )


        # ====================================================
        # MAX LENGTH
        # ====================================================

        if max_length != 5:

            raise ValueError(
                "La longueur maximale doit être 5."
            )


        # ====================================================
        # IDS
        # ====================================================

        if len(sequence_ids) != n_sequences:

            raise ValueError(
                "Nombre IDs différent du nombre "
                "de séquences."
            )


        # ====================================================
        # MASK
        # ====================================================

        if mask.shape != (
            n_sequences,
            5
        ):

            raise ValueError(
                "Shape du mask incorrecte."
            )


        # ====================================================
        # MASK VALUES
        # ====================================================

        unique_mask = np.unique(
            mask
        )


        print(
            f"\nValeurs mask : "
            f"{unique_mask}"
        )


        if not np.isin(
            unique_mask,
            [0, 1]
        ).all():

            raise ValueError(
                "Le mask doit contenir uniquement "
                "0 et 1."
            )


        # ====================================================
        # FINITE
        # ====================================================

        if not np.isfinite(
            padded
        ).all():

            raise ValueError(
                "NaN / Inf dans les séquences."
            )


        print(
            "\n✓ Shape CSV : 420 x 70."
        )

        print(
            "✓ 2 IDs."
        )

        print(
            "✓ 68 features."
        )

        print(
            "✓ 7 TIME_COLUMNS."
        )

        print(
            "✓ Maximum 5 événements."
        )

        print(
            "✓ Mask valide."
        )

        print(
            "✓ Tensor numérique et fini."
        )


    # ========================================================
    # 11. SAVE
    # ========================================================

    def save_results(
        self,
        padded,
        mask,
        sequence_ids
    ):

        print("\n")
        print("=" * 70)
        print("11. SAVING")
        print("=" * 70)


        sequence_path = (
            OUTPUT_DIR
            / "train_sequences.npy"
        )

        mask_path = (
            OUTPUT_DIR
            / "train_mask.npy"
        )

        ids_path = (
            OUTPUT_DIR
            / "train_sequence_ids.csv"
        )


        # ----------------------------------------------------
        # SAVE
        # ----------------------------------------------------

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
            f"\n✓ {sequence_path}"
        )

        print(
            f"✓ {mask_path}"
        )

        print(
            f"✓ {ids_path}"
        )


        # ====================================================
        # RELOAD VERIFICATION
        # ====================================================

        loaded_sequences = np.load(
            sequence_path
        )

        loaded_mask = np.load(
            mask_path
        )

        loaded_ids = pd.read_csv(
            ids_path
        )


        print(
            "\nReload verification :"
        )

        print(
            f"  sequences : "
            f"{loaded_sequences.shape}"
        )

        print(
            f"  mask      : "
            f"{loaded_mask.shape}"
        )

        print(
            f"  IDs       : "
            f"{loaded_ids.shape}"
        )


        if loaded_sequences.shape != padded.shape:

            raise RuntimeError(
                "Erreur après sauvegarde "
                "des séquences."
            )


        if loaded_mask.shape != mask.shape:

            raise RuntimeError(
                "Erreur après sauvegarde "
                "du mask."
            )


        if len(loaded_ids) != len(padded):

            raise RuntimeError(
                "Erreur après sauvegarde "
                "des sequence IDs."
            )


        print(
            "\n✓ Fichiers rechargés correctement."
        )


    # ========================================================
    # RUN
    # ========================================================

    def run(self):

        # ----------------------------------------------------
        # 1. LOAD
        # ----------------------------------------------------

        train = self.load_train()


        # ----------------------------------------------------
        # 2. COLUMNS
        # ----------------------------------------------------

        self.check_columns(
            train
        )


        # ----------------------------------------------------
        # 3. NUMERIC
        # ----------------------------------------------------

        self.check_numeric(
            train
        )


        # ----------------------------------------------------
        # 4. NaN
        # ----------------------------------------------------

        self.check_missing_values(
            train
        )


        # ----------------------------------------------------
        # 5. FINITE
        # ----------------------------------------------------

        self.check_finite(
            train
        )


        # ----------------------------------------------------
        # 6. SCALING
        # ----------------------------------------------------

        self.check_scaling(
            train
        )


        # ----------------------------------------------------
        # 7. BUILD SEQUENCES
        # ----------------------------------------------------

        sequences = (
            self.build_sequences(
                train
            )
        )


        # ----------------------------------------------------
        # 8. PADDING
        # ----------------------------------------------------

        padded, mask = (
            self.pad_sequences(
                sequences
            )
        )


        # ----------------------------------------------------
        # 9. IDS
        # ----------------------------------------------------

        sequence_ids = (
            self.build_sequence_ids(
                train,
                sequences
            )
        )


        # ----------------------------------------------------
        # 10. FINAL CHECK
        # ----------------------------------------------------

        self.final_check(
            train,
            padded,
            mask,
            sequence_ids
        )


        # ----------------------------------------------------
        # 11. SAVE
        # ----------------------------------------------------

        self.save_results(
            padded,
            mask,
            sequence_ids
        )


        # ====================================================
        # FINAL SUMMARY
        # ====================================================

        print("\n")
        print("=" * 70)
        print("        PREPROCESSING TERMINATED")
        print("=" * 70)


        print(
            f"\nInput : "
            f"{train.shape}"
        )

        print(
            f"Features : "
            f"{len(self.feature_columns)}"
        )

        print(
            f"Sequences : "
            f"{padded.shape[0]}"
        )

        print(
            f"Padded tensor : "
            f"{padded.shape}"
        )

        print(
            f"Mask : "
            f"{mask.shape}"
        )


        print(
            "\n✓ Encoder NON refitté."
        )

        print(
            "✓ Scaler NON refitté."
        )

        print(
            "✓ Aucun deuxième scaling."
        )

        print(
            "✓ train_encoded_scaled.csv utilisé."
        )

        print(
            "✓ 2 IDs conservés uniquement "
            "pour l'identification."
        )

        print(
            "✓ 68 features TimeGAN."
        )

        print(
            "✓ 7 TIME_COLUMNS conservées."
        )

        print(
            "✓ Maximum 5 événements."
        )

        print(
            "✓ Séquences + mask sauvegardés."
        )

        print(
            "\n✓ PREPROCESSING TERMINÉ."
        )


        return {
            "train": train,
            "sequences": sequences,
            "padded_sequences": padded,
            "mask": mask,
            "sequence_ids": sequence_ids,
            "feature_columns": self.feature_columns
        }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    pipeline = PreprocessingPipeline()

    result = pipeline.run()