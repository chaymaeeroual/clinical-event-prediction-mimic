from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
SEQUENCE_DIR = DATA_DIR / "sequences"

TRAIN_CSV = (
    DATA_DIR
    / "processed"
    / "train_encoded_scaled.csv"
)

X_PATH = SEQUENCE_DIR / "X_train.npy"
Y_EVENT_PATH = SEQUENCE_DIR / "y_event_train.npy"
Y_TIME_PATH = SEQUENCE_DIR / "y_time_train.npy"
MASK_PATH = SEQUENCE_DIR / "mask_train.npy"
SUBJECT_PATH = SEQUENCE_DIR / "subject_ids_train.npy"
HADM_PATH = SEQUENCE_DIR / "hadm_ids_train.npy"


# ============================================================
# CONFIG
# ============================================================

MAX_SEQUENCE_LENGTH = 5

ID_COLUMNS = [
    "subject_id",
    "hadm_id"
]

EVENT_COLUMN = "clinical_event"
TIME_COLUMN = "clinical_event_time"

EXPECTED_FEATURES = 68


# ============================================================
# LOAD
# ============================================================

def load_data():

    print("=" * 70)
    print("LOAD DATA")
    print("=" * 70)

    df = pd.read_csv(TRAIN_CSV)

    X = np.load(X_PATH)
    y_event = np.load(Y_EVENT_PATH)
    y_time = np.load(Y_TIME_PATH)
    mask = np.load(MASK_PATH)
    subject_ids = np.load(SUBJECT_PATH)
    hadm_ids = np.load(HADM_PATH)

    print(f"\nCSV              : {df.shape}")
    print(f"X                : {X.shape}")
    print(f"y_event          : {y_event.shape}")
    print(f"y_time           : {y_time.shape}")
    print(f"mask             : {mask.shape}")
    print(f"subject_ids      : {subject_ids.shape}")
    print(f"hadm_ids         : {hadm_ids.shape}")

    return (
        df,
        X,
        y_event,
        y_time,
        mask,
        subject_ids,
        hadm_ids
    )


# ============================================================
# CHECK BASIC SHAPES
# ============================================================

def check_shapes(
    X,
    y_event,
    y_time,
    mask,
    subject_ids,
    hadm_ids
):

    print("\n" + "=" * 70)
    print("CHECK SHAPES")
    print("=" * 70)

    assert X.ndim == 3
    assert y_event.ndim == 2
    assert y_time.ndim == 2
    assert mask.ndim == 2

    n = X.shape[0]

    assert X.shape[1] == MAX_SEQUENCE_LENGTH
    assert X.shape[2] == EXPECTED_FEATURES

    assert y_event.shape == (
        n,
        MAX_SEQUENCE_LENGTH
    )

    assert y_time.shape == (
        n,
        MAX_SEQUENCE_LENGTH
    )

    assert mask.shape == (
        n,
        MAX_SEQUENCE_LENGTH
    )

    assert subject_ids.shape == (n,)
    assert hadm_ids.shape == (n,)

    print("✓ X = (N, 5, 68)")
    print("✓ y_event = (N, 5)")
    print("✓ y_time = (N, 5)")
    print("✓ mask = (N, 5)")
    print("✓ IDs alignés")


# ============================================================
# PREPARE ORIGINAL DATA
# ============================================================

def prepare_dataframe(df):

    df = df.copy()

    df[TIME_COLUMN] = pd.to_numeric(
        df[TIME_COLUMN],
        errors="coerce"
    )

    if df[TIME_COLUMN].isna().any():

        raise ValueError(
            "clinical_event_time contient des NaN."
        )

    df = df.sort_values(
        [
            "hadm_id",
            TIME_COLUMN
        ]
    ).reset_index(drop=True)

    return df


# ============================================================
# DISPLAY ONE REAL HADM
# ============================================================

def display_real_hadm(df):

    print("\n" + "=" * 70)
    print("EXEMPLE REEL D'UN HADM_ID")
    print("=" * 70)

    counts = (
        df.groupby("hadm_id")
        .size()
        .sort_values(ascending=False)
    )

    hadm_id = counts.index[0]

    group = df[
        df["hadm_id"] == hadm_id
    ].copy()

    group = group.sort_values(
        TIME_COLUMN
    ).reset_index(drop=True)

    print(
        f"\nHADM_ID choisi : {hadm_id}"
    )

    print(
        f"Nombre d'événements : {len(group)}"
    )

    print("\nTrajectoire réelle :")

    for i, row in group.iterrows():

        print(
            f"  {i:02d} | "
            f"event={int(row[EVENT_COLUMN])} | "
            f"time={row[TIME_COLUMN]}"
        )

    return hadm_id, group


# ============================================================
# VERIFY TARGET LOGIC
# ============================================================

def verify_target_logic(
    group,
    y_event,
    y_time,
    sequence_index,
    mask
):

    print("\n" + "=" * 70)
    print("VERIFICATION X → NEXT EVENT")
    print("=" * 70)

    events = (
        group[EVENT_COLUMN]
        .astype(int)
        .to_numpy()
    )

    times = (
        group[TIME_COLUMN]
        .astype(float)
        .to_numpy()
    )

    print(
        f"\nSéquence index : "
        f"{sequence_index}"
    )

    print("\nÉvénements réels :")

    for i in range(len(events)):

        print(
            f"  t={i} "
            f"event={events[i]} "
            f"time={times[i]}"
        )

    print("\nTargets attendues :")

    max_target = min(
        len(events) - 1,
        MAX_SEQUENCE_LENGTH
    )

    for t in range(max_target):

        expected_event = events[t + 1]

        expected_time = (
            times[t + 1]
            - times[t]
        )

        actual_event = int(
            y_event[
                sequence_index,
                t
            ]
        )

        actual_time = float(
            y_time[
                sequence_index,
                t
            ]
        )

        print(
            f"\nPosition {t}"
        )

        print(
            f"  Event attendu : "
            f"{expected_event}"
        )

        print(
            f"  Event obtenu   : "
            f"{actual_event}"
        )

        print(
            f"  Temps attendu  : "
            f"{expected_time}"
        )

        print(
            f"  Temps obtenu   : "
            f"{actual_time}"
        )

        if actual_event == expected_event:

            print(
                "  ✓ EVENT CORRECT"
            )

        else:

            print(
                "  ❌ EVENT INCORRECT"
            )

        if np.isclose(
            actual_time,
            expected_time,
            atol=1e-5
        ):

            print(
                "  ✓ TIME CORRECT"
            )

        else:

            print(
                "  ❌ TIME INCORRECT"
            )


# ============================================================
# DISPLAY GENERATED SEQUENCE
# ============================================================

def display_sequence_arrays(
    X,
    y_event,
    y_time,
    mask,
    sequence_index
):

    print("\n" + "=" * 70)
    print("SEQUENCE ARRAYS")
    print("=" * 70)

    print(
        f"\nSequence index : "
        f"{sequence_index}"
    )

    print("\nMask :")

    print(
        mask[sequence_index]
    )

    print("\ny_event :")

    print(
        y_event[sequence_index]
    )

    print("\ny_time :")

    print(
        y_time[sequence_index]
    )

    print("\nX shape :")

    print(
        X[sequence_index].shape
    )

    print("\nX positions utilisées :")

    for t in range(MAX_SEQUENCE_LENGTH):

        if mask[
            sequence_index,
            t
        ] == 1:

            print(
                f"  timestep {t} → "
                "REAL EVENT"
            )

        else:

            print(
                f"  timestep {t} → "
                "PADDING"
            )


# ============================================================
# CHECK ALL HADM IDS
# ============================================================

def check_hadm_alignment(
    df,
    subject_ids,
    hadm_ids
):

    print("\n" + "=" * 70)
    print("CHECK ALIGNMENT HADM")
    print("=" * 70)

    csv_hadm = set(
        df["hadm_id"].unique()
    )

    sequence_hadm = set(
        hadm_ids.tolist()
    )

    missing = (
        sequence_hadm
        - csv_hadm
    )

    if missing:

        print(
            f"❌ HADM absents du CSV : "
            f"{missing}"
        )

    else:

        print(
            "✓ Tous les hadm_id des séquences "
            "existent dans le CSV."
        )

    print(
        f"\nHADM CSV       : "
        f"{len(csv_hadm)}"
    )

    print(
        f"HADM sequences : "
        f"{len(sequence_hadm)}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "#" * 70)
    print("VERIFY SEQUENCE BUILDER")
    print("#" * 70)

    (
        df,
        X,
        y_event,
        y_time,
        mask,
        subject_ids,
        hadm_ids
    ) = load_data()

    check_shapes(
        X,
        y_event,
        y_time,
        mask,
        subject_ids,
        hadm_ids
    )

    df = prepare_dataframe(df)

    check_hadm_alignment(
        df,
        subject_ids,
        hadm_ids
    )

    # --------------------------------------------------------
    # choisir le HADM ayant le plus d'événements
    # --------------------------------------------------------

    hadm_id, group = display_real_hadm(
        df
    )

    # --------------------------------------------------------
    # trouver la séquence correspondante
    # --------------------------------------------------------

    indices = np.where(
        hadm_ids == hadm_id
    )[0]

    if len(indices) == 0:

        raise ValueError(
            "HADM_ID non trouvé dans "
            "les séquences."
        )

    sequence_index = int(
        indices[0]
    )

    # --------------------------------------------------------
    # afficher les arrays
    # --------------------------------------------------------

    display_sequence_arrays(
        X,
        y_event,
        y_time,
        mask,
        sequence_index
    )

    # --------------------------------------------------------
    # vérifier les targets
    # --------------------------------------------------------

    verify_target_logic(
        group,
        y_event,
        y_time,
        sequence_index,
        mask
    )

    print("\n" + "#" * 70)
    print("VERIFICATION TERMINÉE")
    print("#" * 70)


if __name__ == "__main__":
    main()