import os
import joblib
import pandas as pd

from config import CATEGORICAL_COLUMNS, TIME_COLUMNS


class DataEncoder:

    def __init__(self, min_category_frequency=5):
       

        self.min_category_frequency = min_category_frequency

        self.category_mapping = {}

    # =====================================================
    # CONVERSION DES VARIABLES TEMPORELLES
    # =====================================================

    def _convert_time_columns(self, dataframe):

        dataframe = dataframe.copy()

        for column in TIME_COLUMNS:

            if column not in dataframe.columns:
                print(
                    f"Warning : colonne temporelle '{column}' absente."
                )
                continue

            parsed = pd.to_datetime(
                dataframe[column],
                errors="coerce"
            )

            # Conversion en secondes depuis epoch
            dataframe[column] = (
                parsed.astype("int64").astype(float) / 1e9
            )

            # Remettre les dates invalides à NaN
            dataframe.loc[
                parsed.isna(),
                column
            ] = float("nan")

        return dataframe

    # =====================================================
    # FIT
    # =====================================================

    def fit(self, dataframe):

        dataframe = dataframe.copy()

        print("\n========== DATA ENCODER : FIT ==========")

        # Conversion des dates
        dataframe = self._convert_time_columns(dataframe)

        for column in CATEGORICAL_COLUMNS:

            if column not in dataframe.columns:

                print(
                    f"Warning : colonne catégorielle "
                    f"'{column}' absente."
                )

                continue

            # -------------------------------------------------
            # Valeurs manquantes
            # -------------------------------------------------

            values = (
                dataframe[column]
                .fillna("Unknown")
                .astype(str)
            )

            # -------------------------------------------------
            # Fréquence des catégories
            # -------------------------------------------------

            counts = values.value_counts()

            # Catégories suffisamment fréquentes
            top_categories = counts[
                counts >= self.min_category_frequency
            ].index.tolist()

            # -------------------------------------------------
            # Construction du mapping
            # -------------------------------------------------

            mapping = {}

            code = 0

            # Catégories fréquentes
            for category in top_categories:

                # On réserve Unknown et Other
                # pour éviter les conflits
                if category not in ["Unknown", "Other"]:

                    mapping[category] = code
                    code += 1

            # -------------------------------------------------
            # Other
            # -------------------------------------------------

            mapping["Other"] = code
            code += 1

            # -------------------------------------------------
            # Unknown
            # -------------------------------------------------

            mapping["Unknown"] = code

            self.category_mapping[column] = mapping

            # -------------------------------------------------
            # Informations
            # -------------------------------------------------

            rare_count = len(
                counts[
                    counts < self.min_category_frequency
                ]
            )

            print(
                f"{column:25s} | "
                f"catégories totales={len(counts):4d} | "
                f"conservées={len(top_categories):4d} | "
                f"regroupées Other={rare_count:4d} | "
                f"codes={len(mapping):4d}"
            )

        print("\nFit terminé.")

        return self

    # =====================================================
    # TRANSFORM
    # =====================================================

    def transform(self, dataframe):

        dataframe = dataframe.copy()

        print("\n========== DATA ENCODER : TRANSFORM ==========")

        # -------------------------------------------------
        # Dates
        # -------------------------------------------------

        dataframe = self._convert_time_columns(dataframe)

        # -------------------------------------------------
        # Variables catégorielles
        # -------------------------------------------------

        for column in CATEGORICAL_COLUMNS:

            if column not in dataframe.columns:

                print(
                    f"Warning : colonne catégorielle "
                    f"'{column}' absente pendant transform."
                )

                continue

            if column not in self.category_mapping:

                raise ValueError(
                    f"Encoder non fit pour la colonne : {column}"
                )

            mapping = self.category_mapping[column]

            # Valeurs manquantes
            values = (
                dataframe[column]
                .fillna("Unknown")
                .astype(str)
            )

            # -------------------------------------------------
            # Mapping des catégories
            # -------------------------------------------------

            # Si la catégorie existe dans le mapping :
            #      utiliser son code
            #
            # Sinon :
            #      utiliser le code de Other
            #
            other_code = mapping["Other"]
            unknown_code = mapping["Unknown"]

            encoded_values = []

            for value in values:

                # Valeur manquante
                if value == "Unknown":

                    encoded_values.append(unknown_code)

                # Catégorie connue
                elif value in mapping:

                    encoded_values.append(
                        mapping[value]
                    )

                # Catégorie inconnue / rare
                else:

                    encoded_values.append(
                        other_code
                    )

            dataframe[column] = encoded_values

            # Type entier
            dataframe[column] = (
                dataframe[column]
                .astype(int)
            )

        print("Transform terminé.")

        return dataframe

    # =====================================================
    # FIT + TRANSFORM
    # =====================================================

    def fit_transform(self, dataframe):

        self.fit(dataframe)

        return self.transform(dataframe)

    # =====================================================
    # RECUPERER LES COLONNES ENCODEES
    # =====================================================

    def get_encoded_columns(self):

        return [
            column
            for column in CATEGORICAL_COLUMNS
            if column in self.category_mapping
        ]

    # =====================================================
    # AFFICHER LES MAPPINGS
    # =====================================================

    def show_mappings(self):

        print("\n========== CATEGORY MAPPINGS ==========")

        for column, mapping in self.category_mapping.items():

            print(f"\n{column}:")

            for category, code in mapping.items():

                print(
                    f"    {category} -> {code}"
                )

    # =====================================================
    # SAVE
    # =====================================================

    def save(self, path):

        os.makedirs(
            os.path.dirname(path)
            if os.path.dirname(path)
            else ".",
            exist_ok=True
        )

        joblib.dump(
            {
                "category_mapping": self.category_mapping,
                "min_category_frequency": (
                    self.min_category_frequency
                ),
            },
            path
        )

        print(
            f"\nEncoder sauvegardé : {path}"
        )

    # =====================================================
    # LOAD
    # =====================================================

    def load(self, path):

        data = joblib.load(path)

        self.category_mapping = (
            data["category_mapping"]
        )

        self.min_category_frequency = (
            data["min_category_frequency"]
        )

        print(
            f"\nEncoder chargé : {path}"
        )

        return self


# =========================================================
# TEST RAPIDE
# =========================================================

if __name__ == "__main__":

    from config import ID_COLUMNS

    # -----------------------------------------------------
    # Chargement TRAIN
    # -----------------------------------------------------

    train_df = pd.read_csv(
        "data/split/train.csv"
    )

    print(
        f"\nShape avant encoding : "
        f"{train_df.shape}"
    )

    # -----------------------------------------------------
    # Création encoder
    # -----------------------------------------------------

    encoder = DataEncoder(
        min_category_frequency=5
    )

    # -----------------------------------------------------
    # FIT + TRANSFORM
    # -----------------------------------------------------

    encoded_df = encoder.fit_transform(
        train_df
    )

    print(
        f"Shape après encoding : "
        f"{encoded_df.shape}"
    )

    # -----------------------------------------------------
    # Vérification IDs
    # -----------------------------------------------------

    for column in ID_COLUMNS:

        if column not in encoded_df.columns:

            raise ValueError(
                f"[ERREUR] Colonne ID "
                f"'{column}' disparue après encoding."
            )

    print(
        f"\nColonnes ID préservées : "
        f"{ID_COLUMNS}"
    )

    # -----------------------------------------------------
    # Afficher les mappings
    # -----------------------------------------------------

    encoder.show_mappings()

    # -----------------------------------------------------
    # Nombre de colonnes catégorielles
    # -----------------------------------------------------

    print(
        "\nNombre de colonnes catégorielles "
        f"encodées : "
        f"{len(encoder.get_encoded_columns())}"
    )

    # -----------------------------------------------------
    # Sauvegarde
    # -----------------------------------------------------

    encoder.save(
        "artifacts/encoder.pkl"
    )