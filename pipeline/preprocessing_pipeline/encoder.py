# =========================================================
# DATA ENCODER
# =========================================================
#
# Objectif :
#
#   - Encoder les variables catégorielles
#   - Conserver les IDs
#   - Conserver les dates intactes
#   - Construire un mapping GLOBAL pour clinical_event
#   - Regrouper les catégories rares en "Other"
#     pour les AUTRES variables catégorielles
#
# IMPORTANT :
#
# clinical_event = TARGET
#
# Donc :
#
#   DIALYSIS_START
#
# qui apparaît seulement 2 fois dans TRAIN
# NE DOIT PAS devenir "Other".
#
# =========================================================

import os
import joblib
import pandas as pd

from config import (
    CATEGORICAL_COLUMNS,
    TIME_COLUMNS,
    ID_COLUMNS
)


# =========================================================
# DATA ENCODER
# =========================================================

class DataEncoder:

    def __init__(
        self,
        min_category_frequency=5
    ):

        self.min_category_frequency = (
            min_category_frequency
        )

        self.category_mapping = {}

        # -------------------------------------------------
        # La cible n'est PAS regroupée en Other
        # -------------------------------------------------

        self.target_columns = [
            "clinical_event"
        ]

    # =====================================================
    # FIT
    # =====================================================

    def fit(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print(
            "\n" + "=" * 70
        )

        print(
            "                 DATA ENCODER : FIT"
        )

        print(
            "=" * 70
        )

        # =================================================
        # Vérification
        # =================================================

        for column in ID_COLUMNS:

            if column not in dataframe.columns:

                raise ValueError(
                    f"ID manquant : {column}"
                )

        # =================================================
        # Variables catégorielles
        # =================================================

        for column in CATEGORICAL_COLUMNS:

            if column not in dataframe.columns:

                print(
                    f"WARNING : colonne catégorielle "
                    f"'{column}' absente."
                )

                continue

            print(
                f"\n→ {column}"
            )

            # -------------------------------------------------
            # Valeurs
            # -------------------------------------------------

            values = (
                dataframe[column]
                .fillna("Unknown")
                .astype(str)
            )

            counts = values.value_counts()

            # =================================================
            # CAS 1 :
            # clinical_event
            # =================================================
            #
            # IMPORTANT :
            #
            # On conserve TOUTES les classes.
            #
            # Exemple TRAIN :
            #
            # DIALYSIS_START = 2
            #
            # même si fréquence < 5,
            # elle reste une vraie classe.
            #
            # =================================================

            if column in self.target_columns:

                unique_categories = sorted(
                    values.unique()
                )

                mapping = {
                    category: code
                    for code, category
                    in enumerate(
                        unique_categories
                    )
                }

                self.category_mapping[
                    column
                ] = mapping

                print(
                    "   TYPE : TARGET"
                )

                print(
                    f"   Classes : "
                    f"{len(mapping)}"
                )

                for category, code in mapping.items():

                    print(
                        f"      {category:<40} "
                        f"-> {code}"
                    )

                continue

            # =================================================
            # CAS 2 :
            # variables catégorielles normales
            # =================================================

            # -------------------------------------------------
            # Catégories fréquentes
            # -------------------------------------------------

            top_categories = (
                counts[
                    counts >=
                    self.min_category_frequency
                ]
                .index
                .tolist()
            )

            # -------------------------------------------------
            # Mapping
            # -------------------------------------------------

            mapping = {}

            code = 0

            # -------------------------------------------------
            # Catégories fréquentes
            # -------------------------------------------------

            for category in top_categories:

                if category in [
                    "Unknown",
                    "Other"
                ]:

                    continue

                mapping[
                    category
                ] = code

                code += 1

            # -------------------------------------------------
            # Other
            # -------------------------------------------------

            mapping[
                "Other"
            ] = code

            code += 1

            # -------------------------------------------------
            # Unknown
            # -------------------------------------------------

            mapping[
                "Unknown"
            ] = code

            # -------------------------------------------------
            # Sauvegarde mapping
            # -------------------------------------------------

            self.category_mapping[
                column
            ] = mapping

            # -------------------------------------------------
            # Statistiques
            # -------------------------------------------------

            rare_count = len(
                counts[
                    counts <
                    self.min_category_frequency
                ]
            )

            print(
                "   TYPE : CATEGORICAL"
            )

            print(
                f"   Catégories originales : "
                f"{len(counts)}"
            )

            print(
                f"   Catégories conservées : "
                f"{len(top_categories)}"
            )

            print(
                f"   Catégories rares → Other : "
                f"{rare_count}"
            )

            print(
                f"   Codes finaux : "
                f"{len(mapping)}"
            )

        print(
            "\n✓ Encoder FIT terminé."
        )

        return self

    # =====================================================
    # TRANSFORM
    # =====================================================

    def transform(
        self,
        dataframe
    ):

        dataframe = dataframe.copy()

        print(
            "\n" + "=" * 70
        )

        print(
            "              DATA ENCODER : TRANSFORM"
        )

        print(
            "=" * 70
        )

        # =================================================
        # IDs
        # =================================================

        for column in ID_COLUMNS:

            if column not in dataframe.columns:

                raise ValueError(
                    f"ID manquant : {column}"
                )

        # =================================================
        # IMPORTANT :
        #
        # NE PAS CONVERTIR TIME_COLUMNS ICI.
        #
        # Les dates restent datetime/string.
        #
        # Le DataScaler s'en chargera.
        #
        # =================================================

        # =================================================
        # Variables catégorielles
        # =================================================

        for column in CATEGORICAL_COLUMNS:

            if column not in dataframe.columns:

                print(
                    f"WARNING : colonne "
                    f"'{column}' absente."
                )

                continue

            if column not in self.category_mapping:

                raise ValueError(
                    f"Encoder non fitted pour : "
                    f"{column}"
                )

            mapping = (
                self.category_mapping[
                    column
                ]
            )

            values = (
                dataframe[column]
                .fillna("Unknown")
                .astype(str)
            )

            encoded_values = []

            # =================================================
            # TARGET clinical_event
            # =================================================

            if column in self.target_columns:

                for value in values:

                    if value not in mapping:

                        raise ValueError(
                            "\nNouvelle classe "
                            "clinical_event détectée.\n"
                            f"Valeur : {value}\n"
                            f"Mapping TRAIN : "
                            f"{list(mapping.keys())}\n\n"
                            "Une nouvelle classe clinique "
                            "ne doit pas être automatiquement "
                            "convertie en Other."
                        )

                    encoded_values.append(
                        mapping[value]
                    )

            # =================================================
            # AUTRES VARIABLES
            # =================================================

            else:

                other_code = mapping[
                    "Other"
                ]

                unknown_code = mapping[
                    "Unknown"
                ]

                for value in values:

                    # -----------------------------------------
                    # Missing
                    # -----------------------------------------

                    if value == "Unknown":

                        encoded_values.append(
                            unknown_code
                        )

                    # -----------------------------------------
                    # Known
                    # -----------------------------------------

                    elif value in mapping:

                        encoded_values.append(
                            mapping[value]
                        )

                    # -----------------------------------------
                    # Unknown category
                    # -----------------------------------------

                    else:

                        encoded_values.append(
                            other_code
                        )

            # =================================================
            # Conversion
            # =================================================

            dataframe[
                column
            ] = pd.Series(
                encoded_values,
                index=dataframe.index,
                dtype="int64"
            )

        print(
            "✓ Transform terminé."
        )

        return dataframe

    # =====================================================
    # FIT TRANSFORM
    # =====================================================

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

    # =====================================================
    # GET ENCODED COLUMNS
    # =====================================================

    def get_encoded_columns(self):

        return [
            column
            for column in CATEGORICAL_COLUMNS
            if column in self.category_mapping
        ]

    # =====================================================
    # SHOW MAPPINGS
    # =====================================================

    def show_mappings(self):

        print(
            "\n" + "=" * 70
        )

        print(
            "              CATEGORY MAPPINGS"
        )

        print(
            "=" * 70
        )

        for column, mapping in (
            self.category_mapping.items()
        ):

            print(
                f"\n{column}:"
            )

            for category, code in (
                mapping.items()
            ):

                print(
                    f"    {category:<40} -> {code}"
                )

    # =====================================================
    # SAVE
    # =====================================================

    def save(
        self,
        path
    ):

        directory = os.path.dirname(
            path
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        joblib.dump(
            {
                "category_mapping":
                    self.category_mapping,

                "min_category_frequency":
                    self.min_category_frequency,

                "target_columns":
                    self.target_columns,

                "categorical_columns":
                    list(
                        CATEGORICAL_COLUMNS
                    ),

                "time_columns":
                    list(
                        TIME_COLUMNS
                    ),

                "id_columns":
                    list(
                        ID_COLUMNS
                    )
            },
            path
        )

        print(
            f"\n✓ Encoder sauvegardé : "
            f"{path}"
        )

    # =====================================================
    # LOAD
    # =====================================================

    def load(
        self,
        path
    ):

        data = joblib.load(
            path
        )

        self.category_mapping = (
            data[
                "category_mapping"
            ]
        )

        self.min_category_frequency = (
            data[
                "min_category_frequency"
            ]
        )

        self.target_columns = (
            data.get(
                "target_columns",
                ["clinical_event"]
            )
        )

        print(
            f"\n✓ Encoder chargé : "
            f"{path}"
        )

        return self


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    print(
        "\n" + "=" * 70
    )

    print(
        "                 ENCODER TEST"
    )

    print(
        "=" * 70
    )

    # -----------------------------------------------------
    # TRAIN
    # -----------------------------------------------------

    train_df = pd.read_csv(
        "data/split/train.csv"
    )

    print(
        f"\nTrain shape : "
        f"{train_df.shape}"
    )

    # -----------------------------------------------------
    # Encoder
    # -----------------------------------------------------

    encoder = DataEncoder(
        min_category_frequency=5
    )

    train_encoded = (
        encoder.fit_transform(
            train_df
        )
    )

    # -----------------------------------------------------
    # Mapping
    # -----------------------------------------------------

    encoder.show_mappings()

    # -----------------------------------------------------
    # Vérification clinical_event
    # -----------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "        CLINICAL EVENT CHECK"
    )

    print(
        "=" * 70
    )

    event_mapping = (
        encoder.category_mapping[
            "clinical_event"
        ]
    )

    print(
        "\nMapping final :"
    )

    for event, code in (
        event_mapping.items()
    ):

        print(
            f"  {event:<40} -> {code}"
        )

    if len(event_mapping) != 6:

        raise ValueError(
            "\nERREUR : "
            "clinical_event doit contenir "
            "exactement 6 classes."
        )

    if "DIALYSIS_START" not in event_mapping:

        raise ValueError(
            "\nERREUR : "
            "DIALYSIS_START doit être conservé "
            "comme vraie classe."
        )

    print(
        "\n✓ 6 classes clinical_event conservées."
    )

    print(
        "✓ DIALYSIS_START conservé."
    )

    # -----------------------------------------------------
    # Vérification IDs
    # -----------------------------------------------------

    for column in ID_COLUMNS:

        if column not in train_encoded.columns:

            raise ValueError(
                f"ID disparu : {column}"
            )

    print(
        f"\n✓ IDs conservés : {ID_COLUMNS}"
    )

    # -----------------------------------------------------
    # Vérification dates
    # -----------------------------------------------------

    for column in TIME_COLUMNS:

        if column not in train_encoded.columns:

            raise ValueError(
                f"TIME_COLUMN disparue : {column}"
            )

    print(
        f"✓ {len(TIME_COLUMNS)} "
        "colonnes temporelles conservées."
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    encoder.save(
        "artifacts/encoder.pkl"
    )

    print(
        "\n" + "=" * 70
    )

    print(
        "                  ENCODER OK"
    )

    print(
        "=" * 70
    )