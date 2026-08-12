import os
import numpy as np
import pandas as pd
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

SEQUENCES_PATH = "artifacts/final/final_sequences.npy"
LENGTHS_PATH = "artifacts/final/final_lengths.npy"
METADATA_PATH = "artifacts/final/final_metadata.csv"

SCALER_PATH = "artifacts/scaler.pkl"
ENCODER_PATH = "artifacts/encoder.pkl"

OUTPUT_DIR = "artifacts/final"
OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "final_inverse.csv"
)


# ============================================================
# TEMPORAL COLUMNS
# ============================================================

TEMPORAL_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "first_administration_time",
    "last_administration_time",
    "lab_time",
    "clinical_event_time",
    "hcpcs_time"
]


# ============================================================
# CHARGEMENT
# ============================================================

def load_data():

    print("\n" + "=" * 70)
    print("1. LOADING FINAL DATA")
    print("=" * 70)

    if not os.path.exists(SEQUENCES_PATH):
        raise FileNotFoundError(
            f"Sequences introuvables : {SEQUENCES_PATH}"
        )

    if not os.path.exists(LENGTHS_PATH):
        raise FileNotFoundError(
            f"Lengths introuvables : {LENGTHS_PATH}"
        )

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(
            f"Metadata introuvable : {METADATA_PATH}"
        )

    sequences = np.load(
        SEQUENCES_PATH
    )

    lengths = np.load(
        LENGTHS_PATH
    )

    metadata = pd.read_csv(
        METADATA_PATH
    )

    print(
        "Sequences shape :",
        sequences.shape
    )

    print(
        "Lengths shape   :",
        lengths.shape
    )

    print(
        "Metadata shape  :",
        metadata.shape
    )

    return sequences, lengths, metadata


# ============================================================
# VALIDATION
# ============================================================

def validate_data(
    sequences,
    lengths,
    metadata
):

    print("\n" + "=" * 70)
    print("2. DATA VALIDATION")
    print("=" * 70)

    n_sequences = sequences.shape[0]
    sequence_length = sequences.shape[1]
    n_features = sequences.shape[2]

    if len(lengths) != n_sequences:

        raise ValueError(
            f"Nombre de lengths incorrect : "
            f"{len(lengths)} != {n_sequences}"
        )

    if len(metadata) != n_sequences:

        raise ValueError(
            f"Nombre de metadata incorrect : "
            f"{len(metadata)} != {n_sequences}"
        )

    if n_features != 68:

        raise ValueError(
            f"Nombre de features incorrect : "
            f"{n_features} au lieu de 68"
        )

    if np.isnan(sequences).any():

        raise ValueError(
            "NaN détectés dans les séquences."
        )

    if np.isinf(sequences).any():

        raise ValueError(
            "Inf détectés dans les séquences."
        )

    print(
        "Nombre de séquences :",
        n_sequences
    )

    print(
        "Sequence length :",
        sequence_length
    )

    print(
        "Features :",
        n_features
    )

    print(
        "✓ 68 features présentes."
    )

    print(
        "✓ Aucun NaN."
    )

    print(
        "✓ Aucun Inf."
    )


# ============================================================
# CHARGEMENT SCALER
# ============================================================

def load_scaler():

    print("\n" + "=" * 70)
    print("3. LOADING SCALER")
    print("=" * 70)

    if not os.path.exists(SCALER_PATH):

        raise FileNotFoundError(
            f"Scaler introuvable : {SCALER_PATH}"
        )

    scaler_data = joblib.load(
        SCALER_PATH
    )

    # --------------------------------------------------------
    # Ton scaler.pkl contient :
    #
    # {
    #     "scaler": ...,
    #     "columns": ...,
    #     "fitted_columns": ...
    # }
    # --------------------------------------------------------

    if isinstance(
        scaler_data,
        dict
    ):

        scaler = scaler_data["scaler"]

        fitted_columns = scaler_data[
            "fitted_columns"
        ]

    else:

        scaler = scaler_data

        fitted_columns = list(
            getattr(
                scaler,
                "feature_names_in_",
                []
            )
        )

    print(
        "Nombre de colonnes scalées :",
        len(fitted_columns)
    )

    print(
        "✓ Scaler chargé."
    )

    return scaler, fitted_columns


# ============================================================
# INVERSE SCALING
# ============================================================

def inverse_scaling(
    sequences,
    scaler,
    feature_columns
):

    print("\n" + "=" * 70)
    print("4. INVERSE MINMAX SCALING")
    print("=" * 70)

    n_sequences = sequences.shape[0]
    sequence_length = sequences.shape[1]
    n_features = sequences.shape[2]

    if len(feature_columns) != n_features:

        raise ValueError(
            "Le nombre de colonnes du scaler "
            "ne correspond pas aux features."
        )

    # --------------------------------------------------------
    # Transformer :
    #
    # (N, T, F)
    #
    # en :
    #
    # (N*T, F)
    # --------------------------------------------------------

    flat = sequences.reshape(
        -1,
        n_features
    )

    print(
        "Shape avant inverse scaling :",
        flat.shape
    )

    # --------------------------------------------------------
    # Inverse MinMaxScaler
    # --------------------------------------------------------

    flat_inverse = scaler.inverse_transform(
        flat
    )

    # --------------------------------------------------------
    # Retour vers :
    #
    # (N, T, F)
    # --------------------------------------------------------

    sequences_inverse = flat_inverse.reshape(
        n_sequences,
        sequence_length,
        n_features
    )

    print(
        "Shape après inverse scaling :",
        sequences_inverse.shape
    )

    print(
        "Min après inverse scaling :",
        sequences_inverse.min()
    )

    print(
        "Max après inverse scaling :",
        sequences_inverse.max()
    )

    print(
        "✓ Inverse scaling terminé."
    )

    return sequences_inverse


# ============================================================
# CHARGEMENT ENCODER
# ============================================================

def load_encoder():

    print("\n" + "=" * 70)
    print("5. LOADING ENCODER")
    print("=" * 70)

    if not os.path.exists(ENCODER_PATH):

        print(
            "⚠ encoder.pkl introuvable."
        )

        return None

    encoder_data = joblib.load(
        ENCODER_PATH
    )

    print(
        "Type encoder :",
        type(encoder_data)
    )

    print(
        "✓ Encoder chargé."
    )

    return encoder_data


# ============================================================
# INVERSE ENCODING
# ============================================================

def inverse_encoding(
    dataframe,
    encoder
):

    print("\n" + "=" * 70)
    print("6. INVERSE ENCODING")
    print("=" * 70)

    if encoder is None:

        print(
            "⚠ Aucun encoder disponible."
        )

        print(
            "Les valeurs restent dans leur "
            "représentation numérique."
        )

        return dataframe

    # --------------------------------------------------------
    # CAS 1 :
    # DataEncoder possède inverse_transform()
    # --------------------------------------------------------

    if hasattr(
        encoder,
        "inverse_transform"
    ):

        try:

            dataframe = encoder.inverse_transform(
                dataframe
            )

            print(
                "✓ inverse_transform() appliqué."
            )

            return dataframe

        except Exception as e:

            print(
                "⚠ inverse_transform impossible :",
                e
            )

    # --------------------------------------------------------
    # CAS 2 :
    # encoder sauvegardé comme dictionnaire
    # --------------------------------------------------------

    if isinstance(
        encoder,
        dict
    ):

        print(
            "Encoder sauvegardé sous forme "
            "de dictionnaire."
        )

        # Plusieurs architectures possibles.
        # On recherche automatiquement les mappings.

        mappings = (
            encoder.get("mappings")
            or encoder.get("encoders")
            or encoder.get("category_mappings")
        )

        if mappings is None:

            print(
                "⚠ Aucun mapping d'encodage trouvé."
            )

            return dataframe

        for column, mapping in mappings.items():

            if column not in dataframe.columns:

                continue

            # mapping :
            #
            # catégorie -> code
            #
            # On construit :
            #
            # code -> catégorie

            if isinstance(
                mapping,
                dict
            ):

                inverse_mapping = {
                    value: key
                    for key, value
                    in mapping.items()
                }

                dataframe[column] = (
                    dataframe[column]
                    .round()
                    .map(inverse_mapping)
                )

                print(
                    f"✓ {column} décodée."
                )

    return dataframe


# ============================================================
# CONSTRUCTION DATAFRAME
# ============================================================

def build_dataframe(
    sequences,
    lengths,
    metadata,
    feature_columns
):

    print("\n" + "=" * 70)
    print("7. BUILDING FINAL DATAFRAME")
    print("=" * 70)

    n_sequences = sequences.shape[0]
    sequence_length = sequences.shape[1]

    rows = []

    for sequence_id in range(
        n_sequences
    ):

        # ----------------------------------------------------
        # Metadata de la séquence
        # ----------------------------------------------------

        meta = metadata.iloc[
            sequence_id
        ]

        # ----------------------------------------------------
        # Longueur réelle
        # ----------------------------------------------------

        length = int(
            lengths[sequence_id]
        )

        # Sécurité
        length = min(
            length,
            sequence_length
        )

        # ----------------------------------------------------
        # Chaque timestep devient une ligne
        # ----------------------------------------------------

        for timestep in range(
            length
        ):

            values = sequences[
                sequence_id,
                timestep
            ]

            row = {}

            # ------------------------------------------------
            # IDs / metadata
            # ------------------------------------------------

            if "sequence_id" in metadata.columns:

                row["sequence_id"] = meta[
                    "sequence_id"
                ]

            else:

                row["sequence_id"] = sequence_id

            if "subject_id" in metadata.columns:

                row["subject_id"] = meta[
                    "subject_id"
                ]

            if "hadm_id" in metadata.columns:

                row["hadm_id"] = meta[
                    "hadm_id"
                ]

            if "source" in metadata.columns:

                row["source"] = meta[
                    "source"
                ]

            row["timestep"] = timestep

            row["sequence_length"] = length

            # ------------------------------------------------
            # Features
            # ------------------------------------------------

            for feature_index, feature_name in enumerate(
                feature_columns
            ):

                row[feature_name] = values[
                    feature_index
                ]

            rows.append(
                row
            )

    dataframe = pd.DataFrame(
        rows
    )

    print(
        "Final DataFrame shape :",
        dataframe.shape
    )

    return dataframe


# ============================================================
# CHECK FINAL
# ============================================================

def final_check(
    dataframe,
    feature_columns
):

    print("\n" + "=" * 70)
    print("8. FINAL CHECK")
    print("=" * 70)

    print(
        "Rows :",
        len(dataframe)
    )

    print(
        "Columns :",
        len(dataframe.columns)
    )

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    id_columns = [
        column
        for column in [
            "sequence_id",
            "subject_id",
            "hadm_id",
            "source"
        ]
        if column in dataframe.columns
    ]

    print(
        "\nID / metadata columns :",
        id_columns
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    present_features = [
        column
        for column in feature_columns
        if column in dataframe.columns
    ]

    print(
        "Features présentes :",
        len(present_features)
    )

    if len(present_features) != 68:

        print(
            "⚠ Attention : "
            f"{len(present_features)} "
            "features trouvées."
        )

    else:

        print(
            "✓ Exactement 68 features."
        )

    # --------------------------------------------------------
    # NaN
    # --------------------------------------------------------

    nan_count = dataframe[
        present_features
    ].isna().sum().sum()

    print(
        "NaN dans les features :",
        nan_count
    )

    # --------------------------------------------------------
    # Inf
    # --------------------------------------------------------

    numeric_values = dataframe[
        present_features
    ].select_dtypes(
        include=[np.number]
    )

    inf_count = np.isinf(
        numeric_values.to_numpy()
    ).sum()

    print(
        "Inf dans les features :",
        inf_count
    )

    # --------------------------------------------------------
    # Source
    # --------------------------------------------------------

    if "source" in dataframe.columns:

        print(
            "\nSource distribution :"
        )

        print(
            dataframe["source"]
            .value_counts()
        )


# ============================================================
# SAVE
# ============================================================

def save_dataframe(
    dataframe
):

    print("\n" + "=" * 70)
    print("9. SAVING")
    print("=" * 70)

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    dataframe.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print(
        "✓ Fichier sauvegardé :"
    )

    print(
        OUTPUT_PATH
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "              INVERSE PREPROCESSING"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # 1. Load
    # --------------------------------------------------------

    sequences, lengths, metadata = load_data()

    # --------------------------------------------------------
    # 2. Validate
    # --------------------------------------------------------

    validate_data(
        sequences,
        lengths,
        metadata
    )

    # --------------------------------------------------------
    # 3. Scaler
    # --------------------------------------------------------

    scaler, feature_columns = load_scaler()

    # --------------------------------------------------------
    # Vérification
    # --------------------------------------------------------

    if len(feature_columns) != 68:

        raise ValueError(
            f"Le scaler contient "
            f"{len(feature_columns)} colonnes "
            f"au lieu de 68."
        )

    # --------------------------------------------------------
    # 4. Inverse scaling
    # --------------------------------------------------------

    sequences_inverse = inverse_scaling(
        sequences,
        scaler,
        feature_columns
    )

    # --------------------------------------------------------
    # 5. Build DataFrame
    # --------------------------------------------------------

    dataframe = build_dataframe(
        sequences_inverse,
        lengths,
        metadata,
        feature_columns
    )

    # --------------------------------------------------------
    # 6. Encoder
    # --------------------------------------------------------

    encoder = load_encoder()

    dataframe = inverse_encoding(
        dataframe,
        encoder
    )

    # --------------------------------------------------------
    # 7. Final check
    # --------------------------------------------------------

    final_check(
        dataframe,
        feature_columns
    )

    # --------------------------------------------------------
    # 8. Save
    # --------------------------------------------------------

    save_dataframe(
        dataframe
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "INVERSE PREPROCESSING FINISHED"
    )

    print(
        "=" * 70
    )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()