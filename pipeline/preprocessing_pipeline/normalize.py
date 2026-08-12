
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler

from config import (
    ID_COLUMNS,
    TIME_COLUMNS
)


# =========================================================
# DATA SCALER
# =========================================================

class DataScaler:

    def __init__(self):

        # -------------------------------------------------
        # Scaler
        # -------------------------------------------------

        self.scaler = MinMaxScaler()

        # -------------------------------------------------
        # Colonnes réellement utilisées pour TimeGAN
        #
        # IMPORTANT :
        # Toutes les colonnes sauf les IDs.
        #
        # Donc :
        #
        # 70 colonnes
        # - 2 IDs
        # = 68 features
        #
        # -------------------------------------------------

        self.fitted_columns = []

        # -------------------------------------------------
        # Colonnes temporelles
        # -------------------------------------------------

        self.time_columns = list(
            TIME_COLUMNS
        )

        # -------------------------------------------------
        # Référence temporelle pour chaque colonne
        #
        # Exemple :
        #
        # clinical_event_time
        #      ↓
        # première date valide = référence
        #      ↓
        # temps relatif en secondes
        #
        # -------------------------------------------------

        self.time_references = {}


# =========================================================
# 1. CONVERSION DES DATES EN NUMERIQUE
# =========================================================

    def convert_time_columns_to_numeric(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print(
            "\n========== TEMPORAL COLUMNS → NUMERIC =========="
        )

        for column in self.time_columns:

            # -------------------------------------------------
            # Vérification
            # -------------------------------------------------

            if column not in dataframe.columns:

                raise ValueError(
                    f"Colonne temporelle absente : "
                    f"{column}"
                )

            print(
                f"\n→ {column}"
            )

            # -------------------------------------------------
            # Conversion datetime
            # -------------------------------------------------

            dataframe[column] = pd.to_datetime(
                dataframe[column],
                errors="coerce"
            )

            # -------------------------------------------------
            # Nombre de dates valides
            # -------------------------------------------------

            valid_mask = (
                dataframe[column].notna()
            )

            valid_count = int(
                valid_mask.sum()
            )

            missing_count = int(
                dataframe[column].isna().sum()
            )

            print(
                f"   Dates valides : "
                f"{valid_count}"
            )

            print(
                f"   Dates absentes : "
                f"{missing_count}"
            )

            # -------------------------------------------------
            # Vérification
            # -------------------------------------------------

            if valid_count == 0:

                raise ValueError(
                    f"Aucune date valide dans "
                    f"la colonne : {column}"
                )

            # -------------------------------------------------
            # Référence temporelle
            #
            # On prend la date minimale.
            # -------------------------------------------------

            reference = (
                dataframe.loc[
                    valid_mask,
                    column
                ].min()
            )

            self.time_references[
                column
            ] = reference

            print(
                f"   Référence : {reference}"
            )

            # -------------------------------------------------
            # Conversion en secondes relatives
            # -------------------------------------------------

            dataframe[column] = (
                dataframe[column]
                - reference
            ).dt.total_seconds()

            # -------------------------------------------------
            # Vérification numérique
            # -------------------------------------------------

            valid_values = dataframe.loc[
                valid_mask,
                column
            ]

            print(
                f"   Numeric min : "
                f"{valid_values.min()}"
            )

            print(
                f"   Numeric max : "
                f"{valid_values.max()}"
            )

        print(
            "\n✓ Toutes les colonnes temporelles "
            "ont été converties en numérique."
        )

        return dataframe


# =========================================================
# 2. FIT
# =========================================================

    def fit(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print(
            "\n" + "=" * 70
        )

        print(
            "                 DATA SCALER : FIT"
        )

        print(
            "=" * 70
        )

        # =================================================
        # 1. Vérification des IDs
        # =================================================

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

        # =================================================
        # 2. Vérification des colonnes temporelles
        # =================================================

        missing_time = [
            column
            for column in self.time_columns
            if column not in dataframe.columns
        ]

        if missing_time:

            raise ValueError(
                "Colonnes temporelles manquantes : "
                f"{missing_time}"
            )

        print(
            f"✓ {len(self.time_columns)} "
            "colonnes temporelles présentes."
        )

        # =================================================
        # 3. Conversion temporelle
        # =================================================

        dataframe = (
            self.convert_time_columns_to_numeric(
                dataframe
            )
        )

        # =================================================
        # 4. DEFINITION DES 68 FEATURES
        # =================================================
        #
        # IMPORTANT :
        #
        # On ne dépend PAS de NUMERICAL_COLUMNS.
        #
        # On prend toutes les colonnes sauf les IDs.
        #
        # Cela garantit que :
        #
        #     70 colonnes
        #     - 2 IDs
        #     = 68 features
        #
        # Les 7 dates sont donc incluses.
        #
        # =================================================

        self.fitted_columns = [
            column
            for column in dataframe.columns
            if column not in ID_COLUMNS
        ]

        # =================================================
        # 5. Vérification nombre features
        # =================================================

        print(
            "\n========== FEATURE CHECK =========="
        )

        print(
            f"Colonnes totales : "
            f"{len(dataframe.columns)}"
        )

        print(
            f"IDs : "
            f"{len(ID_COLUMNS)}"
        )

        print(
            f"Features TimeGAN : "
            f"{len(self.fitted_columns)}"
        )

        if len(self.fitted_columns) != 68:

            raise ValueError(
                "\nERREUR : le nombre de features "
                "TimeGAN doit être exactement 68.\n"
                f"Reçu : {len(self.fitted_columns)}\n"
                f"Colonnes : {self.fitted_columns}"
            )

        print(
            "✓ Exactement 68 features TimeGAN."
        )

        # =================================================
        # 6. Vérification IDs
        # =================================================

        for column in ID_COLUMNS:

            if column in self.fitted_columns:

                raise ValueError(
                    f"L'ID {column} a été inclus "
                    "dans les features TimeGAN."
                )

        print(
            "✓ Les IDs sont exclus du scaling."
        )

        # =================================================
        # 7. Vérification features numériques
        # =================================================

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
                "\nLes features suivantes "
                "ne sont pas numériques :\n"
                f"{non_numeric}"
            )

        print(
            "✓ Les 68 features sont numériques."
        )

        # =================================================
        # 8. Traitement des NaN
        # =================================================

        print(
            "\n========== NaN CHECK =========="
        )

        nan_counts = (
            dataframe[
                self.fitted_columns
            ]
            .isna()
            .sum()
        )

        nan_counts = (
            nan_counts[
                nan_counts > 0
            ]
        )

        if len(nan_counts) > 0:

            print(
                "NaN détectés :"
            )

            for column, count in (
                nan_counts.items()
            ):

                print(
                    f"   {column:35s} | "
                    f"{int(count)} NaN"
                )

            # -------------------------------------------------
            # Pour le scaling :
            # NaN → 0
            #
            # Important :
            # les colonnes temporelles absentes ont déjà
            # été transformées en NaN.
            #
            # Elles deviennent donc 0 avant scaling.
            #
            # -------------------------------------------------

            dataframe[
                self.fitted_columns
            ] = (
                dataframe[
                    self.fitted_columns
                ].fillna(0.0)
            )

            print(
                "\n✓ NaN remplacés par 0.0 "
                "avant scaling."
            )

        else:

            print(
                "✓ Aucun NaN."
            )

        # =================================================
        # 9. Vérification Inf
        # =================================================

        values = dataframe[
            self.fitted_columns
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(
            values
        ).all():

            raise ValueError(
                "NaN ou Inf détecté avant "
                "le scaling."
            )

        print(
            "✓ Aucune valeur Inf."
        )

        # =================================================
        # 10. FIT MINMAX
        # =================================================

        print(
            "\n========== MINMAX SCALER =========="
        )

        self.scaler.fit(
            dataframe[
                self.fitted_columns
            ]
        )

        print(
            "✓ MinMaxScaler fitted sur "
            f"{len(self.fitted_columns)} features."
        )

        return self


# =========================================================
# 3. TRANSFORM
# =========================================================

    def transform(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print(
            "\n" + "=" * 70
        )

        print(
            "              DATA SCALER : TRANSFORM"
        )

        print(
            "=" * 70
        )

        if not self.fitted_columns:

            raise ValueError(
                "Le scaler n'est pas fitted."
            )

        # =================================================
        # 1. Vérification IDs
        # =================================================

        missing_ids = [
            column
            for column in ID_COLUMNS
            if column not in dataframe.columns
        ]

        if missing_ids:

            raise ValueError(
                f"IDs manquants : {missing_ids}"
            )

        # =================================================
        # 2. Conversion des dates
        # =================================================

        for column in self.time_columns:

            if column not in dataframe.columns:

                raise ValueError(
                    f"Colonne temporelle absente : "
                    f"{column}"
                )

            # -------------------------------------------------
            # Conversion datetime
            # -------------------------------------------------

            dataframe[column] = pd.to_datetime(
                dataframe[column],
                errors="coerce"
            )

            # -------------------------------------------------
            # Utiliser EXACTEMENT la même référence
            # que pendant le fit.
            # -------------------------------------------------

            if column not in self.time_references:

                raise ValueError(
                    f"Référence temporelle absente "
                    f"pour {column}."
                )

            reference = (
                self.time_references[
                    column
                ]
            )

            dataframe[column] = (
                dataframe[column]
                - reference
            ).dt.total_seconds()

        # =================================================
        # 3. Vérification des 68 features
        # =================================================

        missing_features = [
            column
            for column in self.fitted_columns
            if column not in dataframe.columns
        ]

        if missing_features:

            raise ValueError(
                "Features manquantes pendant "
                f"transform : {missing_features}"
            )

        # =================================================
        # 4. NaN
        # =================================================

        dataframe[
            self.fitted_columns
        ] = (
            dataframe[
                self.fitted_columns
            ].fillna(0.0)
        )

        # =================================================
        # 5. Vérification avant scaling
        # =================================================

        values = dataframe[
            self.fitted_columns
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(
            values
        ).all():

            raise ValueError(
                "NaN ou Inf détecté avant "
                "transform."
            )

        # =================================================
        # 6. SCALING
        # =================================================

        dataframe[
            self.fitted_columns
        ] = self.scaler.transform(
            dataframe[
                self.fitted_columns
            ]
        )

        # =================================================
        # 7. Vérification après scaling
        # =================================================

        scaled_values = dataframe[
            self.fitted_columns
        ].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(
            scaled_values
        ).all():

            raise ValueError(
                "NaN ou Inf après scaling."
            )

        # =================================================
        # 8. Vérification ordre colonnes
        # =================================================

        print(
            f"\n✓ {len(self.fitted_columns)} "
            "features transformées."
        )

        print(
            "✓ Les IDs ne sont pas normalisés."
        )

        return dataframe


# =========================================================
# 4. FIT + TRANSFORM
# =========================================================

    def fit_transform(
        self,
        dataframe
    ):

        self.fit(
            dataframe
        )

        return self.transform(
            dataframe
        )


# =========================================================
# 5. SAVE
# =========================================================

    def save(
        self,
        path
    ):

        directory = os.path.dirname(
            path
        )

        os.makedirs(
            directory
            if directory
            else ".",
            exist_ok=True
        )

        joblib.dump(
            {
                "scaler": self.scaler,

                "fitted_columns":
                    self.fitted_columns,

                "time_columns":
                    self.time_columns,

                "time_references":
                    self.time_references,

                "id_columns":
                    ID_COLUMNS
            },
            path
        )

        print(
            f"\n✓ Scaler sauvegardé : "
            f"{path}"
        )


# =========================================================
# 6. LOAD
# =========================================================

    def load(
        self,
        path
    ):

        data = joblib.load(
            path
        )

        self.scaler = data[
            "scaler"
        ]

        self.fitted_columns = list(
            data[
                "fitted_columns"
            ]
        )

        self.time_columns = list(
            data[
                "time_columns"
            ]
        )

        self.time_references = data[
            "time_references"
        ]

        # -------------------------------------------------
        # Vérification
        # -------------------------------------------------

        if len(
            self.fitted_columns
        ) != 68:

            raise ValueError(
                "Le scaler chargé ne contient pas "
                "exactement 68 features."
            )

        print(
            f"\n✓ Scaler chargé : "
            f"{path}"
        )

        print(
            f"✓ Features : "
            f"{len(self.fitted_columns)}"
        )

        return self


# =========================================================
# 7. TEST RAPIDE
# =========================================================

if __name__ == "__main__":

    from encoder import DataEncoder

    print(
        "\n" + "=" * 70
    )

    print(
        "             NORMALIZATION TEST"
    )

    print(
        "=" * 70
    )

    # =====================================================
    # LOAD TRAIN
    # =====================================================

    train_df = pd.read_csv(
        "data/split/train.csv"
    )

    print(
        f"\nShape avant encoding : "
        f"{train_df.shape}"
    )

    # =====================================================
    # ENCODING
    # =====================================================

    encoder = DataEncoder(
        min_category_frequency=5
    )

    train_encoded = (
        encoder.fit_transform(
            train_df
        )
    )

    print(
        f"Shape après encoding : "
        f"{train_encoded.shape}"
    )

    # =====================================================
    # NORMALISATION
    # =====================================================

    scaler = DataScaler()

    train_scaled = (
        scaler.fit_transform(
            train_encoded
        )
    )

    print(
        f"\nShape après normalisation : "
        f"{train_scaled.shape}"
    )

    # =====================================================
    # COLUMN CHECK
    # =====================================================

    print(
        "\n========== FINAL COLUMN CHECK =========="
    )

    # -----------------------------------------------------
    # IDs
    # -----------------------------------------------------

    for column in ID_COLUMNS:

        if column not in train_scaled.columns:

            raise ValueError(
                f"ID absent : {column}"
            )

    print(
        f"✓ IDs présents : {ID_COLUMNS}"
    )

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------

    feature_columns = [
        column
        for column in train_scaled.columns
        if column not in ID_COLUMNS
    ]

    print(
        f"Nombre total colonnes : "
        f"{len(train_scaled.columns)}"
    )

    print(
        f"Nombre IDs : "
        f"{len(ID_COLUMNS)}"
    )

    print(
        f"Nombre features : "
        f"{len(feature_columns)}"
    )

    if len(feature_columns) != 68:

        raise ValueError(
            "\nERREUR CRITIQUE : "
            "le dataset doit contenir exactement "
            f"68 features.\n"
            f"Reçu : {len(feature_columns)}"
        )

    print(
        "✓ Exactement 68 features."
    )

    # =====================================================
    # TEMPORAL CHECK
    # =====================================================

    print(
        "\n========== TEMPORAL FEATURES CHECK =========="
    )

    if len(TIME_COLUMNS) != 7:

        raise ValueError(
            "TIME_COLUMNS doit contenir exactement "
            f"7 colonnes. Reçu : "
            f"{len(TIME_COLUMNS)}"
        )

    for column in TIME_COLUMNS:

        if column not in feature_columns:

            raise ValueError(
                f"La colonne temporelle "
                f"{column} n'est pas une feature."
            )

        minimum = (
            train_scaled[column]
            .min()
        )

        maximum = (
            train_scaled[column]
            .max()
        )

        print(
            f"{column:35s} | "
            f"min={minimum:.6f} | "
            f"max={maximum:.6f}"
        )

    print(
        "\n✓ Les 7 colonnes temporelles "
        "sont présentes et normalisées."
    )

    # =====================================================
    # SCALER CHECK
    # =====================================================

    print(
        "\n========== SCALER CHECK =========="
    )

    print(
        f"Nombre de colonnes scalées : "
        f"{len(scaler.fitted_columns)}"
    )

    if len(
        scaler.fitted_columns
    ) != 68:

        raise ValueError(
            "Le scaler ne contient pas "
            "les 68 features."
        )

    # -----------------------------------------------------
    # Valeurs
    # -----------------------------------------------------

    feature_values = (
        train_scaled[
            feature_columns
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    minimum = (
        feature_values.min()
    )

    maximum = (
        feature_values.max()
    )

    max_absolute = (
        np.abs(
            feature_values
        ).max()
    )

    print(
        f"Min global : "
        f"{minimum:.6f}"
    )

    print(
        f"Max global : "
        f"{maximum:.6f}"
    )

    print(
        f"Max absolu des 68 features : "
        f"{max_absolute:.6f}"
    )

    # -----------------------------------------------------
    # MinMaxScaler attendu dans [0, 1]
    # -----------------------------------------------------

    if minimum < 0:

        raise ValueError(
            "Une valeur négative est présente "
            "après MinMaxScaler."
        )

    if maximum > 1:

        raise ValueError(
            "Une valeur supérieure à 1 est "
            "présente après MinMaxScaler."
        )

    print(
        "✓ Les 68 features sont dans [0, 1]."
    )

    # =====================================================
    # ID CHECK
    # =====================================================

    print(
        "\n========== ID CHECK =========="
    )

    for column in ID_COLUMNS:

        print(
            f"{column:20s} | "
            f"dtype={train_scaled[column].dtype}"
        )

    print(
        "\n✓ Les IDs ont été conservés."
    )

    # =====================================================
    # SAVE SCALER
    # =====================================================

    scaler.save(
        "artifacts/scaler.pkl"
    )

    # =====================================================
    # SAVE ENCODER
    # =====================================================

    encoder.save(
        "artifacts/encoder.pkl"
    )

    # =====================================================
    # SAVE CSV
    # =====================================================

    output_path = (
        "artifacts/train_encoded_scaled.csv"
    )

    train_scaled.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n✓ Dataset sauvegardé : "
        f"{output_path}"
    )

    # =====================================================
    # FINAL
    # =====================================================

    print(
        "\n" + "=" * 70
    )

    print(
        "          NORMALIZATION TERMINATED"
    )

    print(
        "=" * 70
    )

    print(
        "\n✓ 2 IDs conservés."
    )

    print(
        "✓ 68 features conservées."
    )

    print(
        "✓ 7 colonnes temporelles converties "
        "en numérique."
    )

    print(
        "✓ 68 features normalisées."
    )

    print(
        "✓ train_encoded_scaled.csv créé."
    )

    print(
        "✓ scaler.pkl créé."
    )

    print(
        "✓ encoder.pkl créé."
    )
