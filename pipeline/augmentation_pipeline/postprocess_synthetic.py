import os
import numpy as np
import pandas as pd

INPUT_PATH = "artifacts/final/final_inverse.csv"
OUTPUT_PATH = "artifacts/final_data.csv"



BINARY_COLUMNS = [
   "diabetes_mellitus",
   "hypertension",
   "heart_failure",
   "ischemic_heart_disease",
   "cerebrovascular_disease",
   "chronic_kidney_disease",
   "copd",
   "asthma",
   "chronic_liver_disease",
   "cancer",
   "hyperlipidemia",
   "alzheimer_disease",
   "parkinson_disease",
   "osteoporosis",
   "inflammatory_bowel_disease",
   "has_chronic_disease",
   "major_surgery",
   "cardiac_procedure",
   "respiratory_procedure",
   "digestive_procedure",
   "neurological_procedure",
   "renal_procedure",
   "blood_transfusion",
   "antibiotics_prescription",
   "insulin_prescription",
   "anticoagulants_prescription",
   "vasopressors_prescription",
   "opioids_prescription",
   "antihypertensives_prescription",
   "diuretics_prescription",
   "steroids_prescription",
    "gender"
]



COUNT_COLUMNS = [
    "nb_chronic_diseases",
    "nb_procedures",
    "nb_routes",
    "nb_medication_administrations",
    "nb_transfers",
    "first_careunit",
    "last_careunit",
    "nb_service_diff",
    "first_service",
    "last_service",
    "nb_hcpcs",
    "primary_hcpcs",
    "clinical_event",
    "event_order"
]


# =========================================================
# 3. VERIFICATION DES COLONNES
# =========================================================

def check_columns(df):

    requested = (
        BINARY_COLUMNS
        + COUNT_COLUMNS
    )

    missing = [
        column
        for column in requested
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            "\nColonnes introuvables dans le DataFrame :\n"
            + "\n".join(
                f"  - {column}"
                for column in missing
            )
        )

    print(
        f"\n✓ {len(requested)} colonnes à traiter."
    )


# =========================================================
# 4. TRAITEMENT DES BINAIRES
# =========================================================

def process_binary_columns(df):

    if not BINARY_COLUMNS:
        print(
            "\nAucune colonne binaire configurée."
        )
        return df

    print(
        "\n========== BINARY COLUMNS =========="
    )

    for column in BINARY_COLUMNS:

        print(
            f"\n→ {column}"
        )

        before = df[column].copy()

        # Conversion numérique
        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        # Valeurs manquantes
        nan_count = values.isna().sum()

        if nan_count > 0:

            print(
                f"  NaN détectés : {nan_count}"
            )

            values = values.fillna(0)

        # =================================================
        # Règle :
        #
        # < 0.5  → 0
        # >= 0.5 → 1
        #
        # floor(x + 0.5)
        # =================================================

        values = np.floor(
            values + 0.5
        )

        # Sécurité : binaire uniquement
        values = np.clip(
            values,
            0,
            1
        )

        df[column] = values.astype(np.int64)

        print(
            "  Avant :",
            sorted(
                pd.unique(
                    before.dropna()
                )
            )[:10]
        )

        print(
            "  Après :",
            sorted(
                df[column].unique()
            )
        )

    print(
        "\n✓ Colonnes binaires converties en 0/1."
    )

    return df


# =========================================================
# 5. TRAITEMENT DES COMPTEURS
# =========================================================

def process_count_columns(df):

    if not COUNT_COLUMNS:

        print(
            "\nAucune colonne de comptage configurée."
        )

        return df

    print(
        "\n========== COUNT COLUMNS =========="
    )

    for column in COUNT_COLUMNS:

        print(
            f"\n→ {column}"
        )

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        nan_count = values.isna().sum()

        if nan_count > 0:

            print(
                f"  NaN détectés : {nan_count}"
            )

            values = values.fillna(0)

        # =================================================
        # ARRONDI À L'ENTIER LE PLUS PROCHE
        #
        # 3.1  → 3
        # 3.49 → 3
        # 3.50 → 4
        # 3.8  → 4
        #
        # =================================================

        values = np.floor(
            values + 0.5
        )

        # Un compteur ne peut pas être négatif
        values = np.maximum(
            values,
            0
        )

        df[column] = values.astype(np.int64)

        print(
            "  Min :",
            df[column].min()
        )

        print(
            "  Max :",
            df[column].max()
        )

    print(
        "\n✓ Colonnes de comptage converties en entiers."
    )

    return df


# =========================================================
# 6. VERIFICATION FINALE
# =========================================================

def final_check(df):

    print(
        "\n=============================================="
    )

    print(
        "             FINAL CHECK"
    )

    print(
        "=============================================="
    )

    # -----------------------------------------------------
    # BINARY
    # -----------------------------------------------------

    print(
        "\n========== BINARY CHECK =========="
    )

    for column in BINARY_COLUMNS:

        unique_values = sorted(
            df[column].dropna().unique()
        )

        print(
            f"{column:35s} : {unique_values}"
        )

        invalid = [
            value
            for value in unique_values
            if value not in [0, 1]
        ]

        if invalid:

            raise ValueError(
                f"Valeurs invalides dans {column}: "
                f"{invalid}"
            )

    print(
        "✓ Toutes les colonnes binaires sont 0/1."
    )

    # -----------------------------------------------------
    # COUNT
    # -----------------------------------------------------

    print(
        "\n========== COUNT CHECK =========="
    )

    for column in COUNT_COLUMNS:

        values = df[column]

        # Vérifier les négatifs
        if (values < 0).any():

            raise ValueError(
                f"Valeurs négatives dans {column}"
            )

        # Vérifier que ce sont bien des entiers
        if not np.issubdtype(
            values.dtype,
            np.integer
        ):

            raise ValueError(
                f"{column} n'est pas entier."
            )

        print(
            f"{column:35s} : "
            f"min={values.min()} | "
            f"max={values.max()}"
        )

    print(
        "✓ Toutes les colonnes de comptage sont entières."
    )

    # -----------------------------------------------------
    # NaN
    # -----------------------------------------------------

    print(
        "\n========== NaN CHECK =========="
    )

    nan_total = df.isna().sum().sum()

    if nan_total > 0:

        print(
            f"⚠ NaN restants : {nan_total}"
        )

    else:

        print(
            "✓ Aucun NaN."
        )

    # -----------------------------------------------------
    # INF
    # -----------------------------------------------------

    print(
        "\n========== INF CHECK =========="
    )

    numeric_df = df.select_dtypes(
        include=np.number
    )

    inf_count = np.isinf(
        numeric_df.to_numpy()
    ).sum()

    if inf_count > 0:

        print(
            f"⚠ Inf détectés : {inf_count}"
        )

    else:

        print(
            "✓ Aucun Inf."
        )


# =========================================================
# 7. MAIN
# =========================================================

def main():

    print(
        "\n======================================================"
    )

    print(
        "       POST-TRAITEMENT DES DONNÉES SYNTHÉTIQUES"
    )

    print(
        "======================================================"
    )

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    if not os.path.exists(INPUT_PATH):

        raise FileNotFoundError(
            f"Fichier introuvable : {INPUT_PATH}"
        )

    print(
        "\n========== LOADING DATA =========="
    )

    df = pd.read_csv(
        INPUT_PATH
    )

    print(
        "Shape :",
        df.shape
    )

    print(
        "Colonnes :",
        len(df.columns)
    )

    # -----------------------------------------------------
    # CHECK
    # -----------------------------------------------------

    check_columns(df)

    # -----------------------------------------------------
    # BINARY
    # -----------------------------------------------------

    df = process_binary_columns(
        df
    )

    # -----------------------------------------------------
    # COUNT
    # -----------------------------------------------------

    df = process_count_columns(
        df
    )

    # -----------------------------------------------------
    # FINAL CHECK
    # -----------------------------------------------------

    final_check(df)

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    os.makedirs(
        os.path.dirname(
            OUTPUT_PATH
        ),
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "\n=============================================="
    )

    print(
        "✓ DATASET FINAL SAUVEGARDÉ"
    )

    print(
        "=============================================="
    )

    print(
        "\nFichier :",
        OUTPUT_PATH
    )

    print(
        "Shape :",
        df.shape
    )


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    main()