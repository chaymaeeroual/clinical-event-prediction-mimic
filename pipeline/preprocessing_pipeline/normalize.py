# ============================================================
# normalize.py
# ============================================================
#
# OBJECTIF
# ------------------------------------------------------------
# Préparer définitivement le TRAIN pour la suite du pipeline.
#
# 1. Charger train.csv
# 2. Charger encoder.pkl EXISTANT
# 3. NE JAMAIS refitter l'encoder
# 4. Encoder les 6 colonnes catégorielles
# 5. Convertir les 7 TIME_COLUMNS en secondes relatives
# 6. Calculer les références temporelles UNIQUEMENT sur TRAIN
# 7. FIT MinMaxScaler UNIQUEMENT sur TRAIN
# 8. NE PAS scaler subject_id / hadm_id
# 9. Sauvegarder un vrai scaler.pkl
# 10. Sauvegarder train_encoded_scaled.csv
#
# SORTIE
# ------------------------------------------------------------
# 2 IDs + 68 features = 70 colonnes
#
# IMPORTANT
# ------------------------------------------------------------
# Le Sequence Builder NE DOIT PLUS refaire :
#   - encoder.transform()
#   - scaler.transform()
#   - scaler.fit()
#   - conversion temporelle
#
# Il utilisera directement :
#
# data/processed/train_encoded_scaled.csv
#
# ============================================================

import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

from config import (
    ID_COLUMNS,
    TIME_COLUMNS,
)

from encoder import DataEncoder


# ============================================================
# PATHS
# ============================================================

TRAIN_PATH = Path(
    "data/split/train.csv"
)

ENCODER_PATH = Path(
    "artifacts/encoder.pkl"
)

SCALER_PATH = Path(
    "artifacts/scaler.pkl"
)

TRAIN_OUTPUT_PATH = Path(
    "data/processed/train_encoded_scaled.csv"
)


# ============================================================
# EXPECTED STRUCTURE
# ============================================================

EXPECTED_ID_COLUMNS = [
    "subject_id",
    "hadm_id",
]

EXPECTED_TIME_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "first_administration_time",
    "last_administration_time",
    "lab_time",
    "clinical_event_time",
    "hcpcs_time",
]

EXPECTED_FEATURE_COUNT = 68
EXPECTED_TOTAL_COLUMNS = 70


# ============================================================
# CATEGORICAL COLUMNS
# ============================================================

CATEGORICAL_COLUMNS = [
    "first_careunit",
    "last_careunit",
    "first_service",
    "last_service",
    "primary_hcpcs",
    "clinical_event",
]


# ============================================================
# DATA SCALER
# ============================================================

class DataScaler:

    def __init__(self):

        self.scaler = MinMaxScaler()

        self.fitted_columns = []

        self.time_columns = list(
            EXPECTED_TIME_COLUMNS
        )

        self.time_references = {}

        self.id_columns = list(
            EXPECTED_ID_COLUMNS
        )


    # ========================================================
    # VALIDATE CONFIG
    # ========================================================

    def validate_config(self):

        print("\n")
        print("=" * 70)
        print("SCALER CONFIGURATION")
        print("=" * 70)

        if list(ID_COLUMNS) != EXPECTED_ID_COLUMNS:

            raise ValueError(
                "\nID_COLUMNS incorrect.\n"
                f"Attendu : {EXPECTED_ID_COLUMNS}\n"
                f"Reçu    : {list(ID_COLUMNS)}"
            )

        if list(TIME_COLUMNS) != EXPECTED_TIME_COLUMNS:

            raise ValueError(
                "\nTIME_COLUMNS incorrect.\n"
                f"Attendu : {EXPECTED_TIME_COLUMNS}\n"
                f"Reçu    : {list(TIME_COLUMNS)}"
            )

        print(
            "✓ ID_COLUMNS corrects."
        )

        print(
            "✓ 7 TIME_COLUMNS correctes."
        )


    # ========================================================
    # CHECK BASE COLUMNS
    # ========================================================

    def check_base_columns(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("BASE COLUMN CHECK")
        print("=" * 70)

        missing_ids = [
            column
            for column in self.id_columns
            if column not in dataframe.columns
        ]

        if missing_ids:

            raise ValueError(
                f"IDs manquants : {missing_ids}"
            )

        for column in self.id_columns:

            print(
                f"✓ {column}"
            )


        for column in self.time_columns:

            if column not in dataframe.columns:

                raise ValueError(
                    f"TIME_COLUMN absente : {column}"
                )

        print(
            "✓ Les 7 TIME_COLUMNS sont présentes."
        )


    # ========================================================
    # CONVERT TIME - FIT
    # ========================================================

    def convert_time_fit(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print("\n")
        print("=" * 70)
        print("TIME CONVERSION - TRAIN")
        print("=" * 70)

        for column in self.time_columns:

            parsed = pd.to_datetime(
                dataframe[column],
                errors="coerce"
            )

            valid_mask = parsed.notna()

            valid_count = int(
                valid_mask.sum()
            )

            if valid_count == 0:

                raise ValueError(
                    f"\nAucune date valide dans : {column}"
                )


            # ------------------------------------------------
            # IMPORTANT
            # Référence uniquement TRAIN
            # ------------------------------------------------

            reference = parsed.loc[
                valid_mask
            ].min()


            self.time_references[column] = (
                reference
            )


            # ------------------------------------------------
            # Temps relatif en secondes
            # ------------------------------------------------

            dataframe[column] = (
                parsed - reference
            ).dt.total_seconds()


            print(
                f"✓ {column:35s} "
                f"reference = {reference}"
            )


        return dataframe


    # ========================================================
    # DEFINE FEATURES
    # ========================================================

    def define_features(
        self,
        dataframe
    ):

        self.fitted_columns = [

            column

            for column in dataframe.columns

            if column not in self.id_columns

        ]


        print("\n")
        print("=" * 70)
        print("FEATURE DEFINITION")
        print("=" * 70)

        print(
            f"Nombre de features : "
            f"{len(self.fitted_columns)}"
        )


        if len(
            self.fitted_columns
        ) != EXPECTED_FEATURE_COUNT:

            raise ValueError(
                "\nNombre incorrect de features.\n"
                f"Attendu : {EXPECTED_FEATURE_COUNT}\n"
                f"Reçu    : {len(self.fitted_columns)}\n\n"
                f"Features :\n"
                f"{self.fitted_columns}"
            )


        print(
            "✓ Exactement 68 features."
        )


        print("\n68 FEATURES :")

        for index, column in enumerate(
            self.fitted_columns,
            start=1
        ):

            print(
                f"{index:02d}. {column}"
            )


        # ----------------------------------------------------
        # TIME FEATURES
        # ----------------------------------------------------

        for column in self.time_columns:

            if column not in self.fitted_columns:

                raise ValueError(
                    f"\n{column} absent des 68 features."
                )


        print(
            "\n✓ Les 7 TIME_COLUMNS font partie "
            "des 68 features."
        )


    # ========================================================
    # ENCODE CHECK
    # ========================================================

    def check_numeric(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("NUMERIC CHECK")
        print("=" * 70)

        non_numeric = []

        for column in self.fitted_columns:

            if not pd.api.types.is_numeric_dtype(
                dataframe[column]
            ):

                non_numeric.append(
                    column
                )


        if non_numeric:

            raise TypeError(
                "\nFeatures non numériques :\n"
                + "\n".join(
                    non_numeric
                )
            )


        print(
            "✓ Les 68 features sont numériques."
        )


    # ========================================================
    # MISSING VALUES
    # ========================================================

    def clean_missing_values(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("MISSING VALUES")
        print("=" * 70)

        dataframe = dataframe.copy()

        nan_count = int(
            dataframe[
                self.fitted_columns
            ]
            .isna()
            .sum()
            .sum()
        )


        print(
            f"NaN détectés : {nan_count}"
        )


        if nan_count > 0:

            dataframe[
                self.fitted_columns
            ] = (
                dataframe[
                    self.fitted_columns
                ]
                .fillna(0.0)
            )

            print(
                "✓ NaN remplacés par 0.0."
            )

        else:

            print(
                "✓ Aucun NaN."
            )


        values = dataframe[
            self.fitted_columns
        ].to_numpy(
            dtype=np.float64
        )


        if not np.isfinite(
            values
        ).all():

            raise ValueError(
                "NaN ou Inf détecté avant scaling."
            )


        print(
            "✓ Aucune valeur Inf."
        )


        return dataframe


    # ========================================================
    # FIT
    # ========================================================

    def fit(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("FIT MINMAX SCALER - TRAIN ONLY")
        print("=" * 70)


        self.validate_config()

        self.check_base_columns(
            dataframe
        )


        # ----------------------------------------------------
        # TIME
        # ----------------------------------------------------

        dataframe = self.convert_time_fit(
            dataframe
        )


        # ----------------------------------------------------
        # FEATURES
        # ----------------------------------------------------

        self.define_features(
            dataframe
        )


        # ----------------------------------------------------
        # NUMERIC
        # ----------------------------------------------------

        self.check_numeric(
            dataframe
        )


        # ----------------------------------------------------
        # NaN / Inf
        # ----------------------------------------------------

        dataframe = self.clean_missing_values(
            dataframe
        )


        # ----------------------------------------------------
        # FIT
        # ----------------------------------------------------

        print("\n")
        print(
            "→ FIT uniquement sur TRAIN..."
        )

        self.scaler.fit(
            dataframe[
                self.fitted_columns
            ]
        )


        print(
            "✓ MinMaxScaler FIT uniquement TRAIN."
        )


        # ----------------------------------------------------
        # VERIFY
        # ----------------------------------------------------

        scaled = self.scaler.transform(
            dataframe[
                self.fitted_columns
            ]
        )


        if not np.isfinite(
            scaled
        ).all():

            raise ValueError(
                "Le scaler produit NaN ou Inf."
            )


        minimum = float(
            scaled.min()
        )

        maximum = float(
            scaled.max()
        )


        print(
            f"Min TRAIN après scaling : "
            f"{minimum:.6f}"
        )

        print(
            f"Max TRAIN après scaling : "
            f"{maximum:.6f}"
        )


        if minimum < -1e-9:

            raise ValueError(
                "TRAIN contient une valeur < 0."
            )


        if maximum > 1 + 1e-9:

            raise ValueError(
                "TRAIN contient une valeur > 1."
            )


        print(
            "✓ TRAIN entièrement dans [0,1]."
        )


        return dataframe


    # ========================================================
    # TRANSFORM TRAIN
    # ========================================================

    def transform_train(
        self,
        dataframe
    ):

        print("\n")
        print("=" * 70)
        print("TRANSFORM TRAIN")
        print("=" * 70)


        dataframe = dataframe.copy()


        # ----------------------------------------------------
        # IMPORTANT
        # Le dataframe a déjà été converti dans fit().
        # On recommence proprement ici avec les références
        # déjà calculées.
        # ----------------------------------------------------

        for column in self.time_columns:

            parsed = pd.to_datetime(
                dataframe[column],
                errors="coerce"
            )


            if parsed.isna().all():

                raise ValueError(
                    f"Aucune date valide dans {column}"
                )


            reference = (
                self.time_references[column]
            )


            dataframe[column] = (
                parsed - reference
            ).dt.total_seconds()


        # ----------------------------------------------------
        # NaN
        # ----------------------------------------------------

        dataframe[
            self.fitted_columns
        ] = (
            dataframe[
                self.fitted_columns
            ]
            .fillna(0.0)
        )


        # ----------------------------------------------------
        # SCALING
        # ----------------------------------------------------

        dataframe[
            self.fitted_columns
        ] = self.scaler.transform(
            dataframe[
                self.fitted_columns
            ]
        )


        return dataframe


    # ========================================================
    # SAVE
    # ========================================================

    def save(
        self,
        path
    ):

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )


        artifact = {

            "scaler":
                self.scaler,

            "fitted_columns":
                list(self.fitted_columns),

            "time_columns":
                list(self.time_columns),

            "time_references":
                self.time_references,

            "id_columns":
                list(self.id_columns),

        }


        joblib.dump(
            artifact,
            path
        )


        print("\n")
        print("=" * 70)
        print("SAVE SCALER")
        print("=" * 70)


        print(
            f"✓ scaler.pkl : {path}"
        )


        # ----------------------------------------------------
        # IMMEDIATE RELOAD
        # ----------------------------------------------------

        check = joblib.load(
            path
        )


        if not isinstance(
            check,
            dict
        ):

            raise RuntimeError(
                "scaler.pkl n'est pas un dictionnaire."
            )


        required_keys = [

            "scaler",
            "fitted_columns",
            "time_columns",
            "time_references",
            "id_columns",

        ]


        for key in required_keys:

            if key not in check:

                raise RuntimeError(
                    f"Clé absente dans scaler.pkl : {key}"
                )


        if not isinstance(
            check["scaler"],
            MinMaxScaler
        ):

            raise RuntimeError(
                "Le scaler interne n'est pas MinMaxScaler."
            )


        if len(
            check["fitted_columns"]
        ) != 68:

            raise RuntimeError(
                "scaler.pkl ne contient pas 68 features."
            )


        print(
            "✓ scaler.pkl vérifié."
        )

        print(
            f"✓ Type interne : "
            f"{type(check['scaler'])}"
        )

        print(
            "✓ Features : 68"
        )

        print(
            "✓ 7 références temporelles."
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("NORMALIZATION - TRAIN")
    print("=" * 70)


    # ========================================================
    # 1. CONFIG
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CONFIGURATION")
    print("=" * 70)

    print(
        f"TRAIN   : {TRAIN_PATH}"
    )

    print(
        f"ENCODER : {ENCODER_PATH}"
    )

    print(
        f"SCALER  : {SCALER_PATH}"
    )

    print(
        f"OUTPUT  : {TRAIN_OUTPUT_PATH}"
    )


    # ========================================================
    # 2. FILE CHECK
    # ========================================================

    if not TRAIN_PATH.exists():

        raise FileNotFoundError(
            f"TRAIN introuvable : {TRAIN_PATH}"
        )


    if not ENCODER_PATH.exists():

        raise FileNotFoundError(
            f"encoder.pkl introuvable : {ENCODER_PATH}"
        )


    # ========================================================
    # 3. LOAD TRAIN
    # ========================================================

    print("\n")
    print("=" * 70)
    print("LOADING TRAIN")
    print("=" * 70)


    train_df = pd.read_csv(
        TRAIN_PATH
    )


    print(
        f"Shape TRAIN : {train_df.shape}"
    )


    if train_df.shape[1] != EXPECTED_TOTAL_COLUMNS:

        raise ValueError(
            "\nTRAIN doit contenir exactement "
            f"{EXPECTED_TOTAL_COLUMNS} colonnes.\n"
            f"Reçu : {train_df.shape[1]}"
        )


    # ========================================================
    # 4. LOAD ENCODER
    # ========================================================

    print("\n")
    print("=" * 70)
    print("LOADING EXISTING ENCODER")
    print("=" * 70)


    encoder = DataEncoder(
        min_category_frequency=5
    )


    encoder.load(
        str(ENCODER_PATH)
    )


    print(
        "✓ encoder.pkl chargé."
    )

    print(
        f"Type : {type(encoder)}"
    )


    # ========================================================
    # 5. ENCODER TRANSFORM ONLY
    # ========================================================

    print("\n")
    print("=" * 70)
    print("ENCODING TRAIN")
    print("=" * 70)


    print(
        "→ Aucun encoder.fit()."
    )

    print(
        "→ Mapping TRAIN existant conservé."
    )


    train_encoded = encoder.transform(
        train_df
    )


    print(
        f"✓ TRAIN encoded : "
        f"{train_encoded.shape}"
    )


    # ========================================================
    # 6. CHECK CATEGORICAL COLUMNS
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CATEGORICAL CHECK")
    print("=" * 70)


    for column in CATEGORICAL_COLUMNS:

        if column not in train_encoded.columns:

            raise ValueError(
                f"Colonne catégorielle absente : {column}"
            )


        if not pd.api.types.is_numeric_dtype(
            train_encoded[column]
        ):

            raise TypeError(
                f"{column} n'est pas numérique après encoding."
            )


        print(
            f"✓ {column}"
        )


    # ========================================================
    # 7. CLINICAL EVENT MAPPING
    # ========================================================

    print("\n")
    print("=" * 70)
    print("CLINICAL EVENT MAPPING")
    print("=" * 70)


    if hasattr(
        encoder,
        "category_mapping"
    ):

        if "clinical_event" in encoder.category_mapping:

            mapping = (
                encoder.category_mapping[
                    "clinical_event"
                ]
            )


            for label, code in mapping.items():

                print(
                    f"{label:40s} -> {code}"
                )


    # ========================================================
    # 8. FIT SCALER
    # ========================================================

    scaler = DataScaler()


    # IMPORTANT :
    # FIT uniquement TRAIN

    scaler.fit(
        train_encoded
    )


    # ========================================================
    # 9. TRANSFORM TRAIN
    # ========================================================

    train_scaled = scaler.transform_train(
        train_encoded
    )


    print("\n")
    print("=" * 70)
    print("TRAIN SCALED")
    print("=" * 70)


    print(
        f"Shape : {train_scaled.shape}"
    )


    # ========================================================
    # 10. COLUMN ORDER
    # ========================================================

    expected_columns = (

        EXPECTED_ID_COLUMNS
        +
        scaler.fitted_columns

    )


    actual_columns = list(
        train_scaled.columns
    )


    if actual_columns != expected_columns:

        print(
            "\nATTENDU :"
        )

        print(
            expected_columns
        )


        print(
            "\nOBTENU :"
        )

        print(
            actual_columns
        )


        raise ValueError(
            "Ordre des colonnes incorrect."
        )


    print("\n")
    print("=" * 70)
    print("COLUMN ORDER CHECK")
    print("=" * 70)


    print(
        "✓ subject_id"
    )

    print(
        "✓ hadm_id"
    )

    print(
        "✓ 68 features"
    )

    print(
        "✓ Ordre exact conservé."
    )


    # ========================================================
    # 11. FINAL CHECK
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL TRAIN CHECK")
    print("=" * 70)


    values = train_scaled[
        scaler.fitted_columns
    ].to_numpy(
        dtype=np.float64
    )


    if np.isnan(values).any():

        raise ValueError(
            "NaN présents dans TRAIN final."
        )


    if not np.isfinite(values).all():

        raise ValueError(
            "Inf présents dans TRAIN final."
        )


    minimum = float(
        values.min()
    )

    maximum = float(
        values.max()
    )


    print(
        "✓ Aucun NaN."
    )

    print(
        "✓ Aucun Inf."
    )

    print(
        f"Min : {minimum:.6f}"
    )

    print(
        f"Max : {maximum:.6f}"
    )


    if minimum < -1e-9:

        raise ValueError(
            "TRAIN contient une valeur < 0."
        )


    if maximum > 1 + 1e-9:

        raise ValueError(
            "TRAIN contient une valeur > 1."
        )


    print(
        "✓ Toutes les features TRAIN sont dans [0,1]."
    )


    # ========================================================
    # 12. SAVE SCALER
    # ========================================================

    scaler.save(
        SCALER_PATH
    )


    # ========================================================
    # 13. SAVE TRAIN
    # ========================================================

    print("\n")
    print("=" * 70)
    print("SAVE TRAIN")
    print("=" * 70)


    TRAIN_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )


    train_scaled.to_csv(
        TRAIN_OUTPUT_PATH,
        index=False
    )


    print(
        f"✓ train_encoded_scaled.csv : "
        f"{TRAIN_OUTPUT_PATH}"
    )


    # ========================================================
    # 14. RELOAD TEST
    # ========================================================

    print("\n")
    print("=" * 70)
    print("FINAL ARTIFACT VERIFICATION")
    print("=" * 70)


    artifact = joblib.load(
        SCALER_PATH
    )


    print(
        f"Type : {type(artifact)}"
    )


    if not isinstance(
        artifact,
        dict
    ):

        raise RuntimeError(
            "ERREUR CRITIQUE : scaler.pkl "
            "n'est pas un dict."
        )


    print(
        f"Keys : {list(artifact.keys())}"
    )


    internal_scaler = artifact[
        "scaler"
    ]


    print(
        f"Scaler interne : "
        f"{type(internal_scaler)}"
    )


    if not isinstance(
        internal_scaler,
        MinMaxScaler
    ):

        raise RuntimeError(
            "Scaler interne invalide."
        )


    if len(
        artifact["fitted_columns"]
    ) != EXPECTED_FEATURE_COUNT:

        raise RuntimeError(
            "Nombre de features incorrect."
        )


    if len(
        artifact["time_columns"]
    ) != 7:

        raise RuntimeError(
            "Nombre de TIME_COLUMNS incorrect."
        )


    if len(
        artifact["time_references"]
    ) != 7:

        raise RuntimeError(
            "Nombre de références temporelles incorrect."
        )


    print(
        "✓ scaler.pkl FINAL VALIDE."
    )


    # ========================================================
    # 15. FINAL
    # ========================================================

    print("\n")
    print("=" * 70)
    print("NORMALIZATION TERMINATED")
    print("=" * 70)


    print(
        "\n✓ encoder.pkl existant utilisé."
    )

    print(
        "✓ Encoder NON refitté."
    )

    print(
        "✓ MinMaxScaler FIT uniquement sur TRAIN."
    )

    print(
        "✓ 68 features."
    )

    print(
        "✓ 7 TIME_COLUMNS."
    )

    print(
        "✓ subject_id non scalé."
    )

    print(
        "✓ hadm_id non scalé."
    )

    print(
        "✓ TRAIN dans [0,1]."
    )

    print(
        "✓ scaler.pkl correctement sauvegardé."
    )

    print(
        "✓ train_encoded_scaled.csv correctement sauvegardé."
    )

    print(
        "\n>>> PROCHAINE ÉTAPE : sequence_builder.py"
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()