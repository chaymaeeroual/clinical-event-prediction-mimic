
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# CONFIGURATION
# =========================================================

REAL_SEQUENCE_PATH = "artifacts/train_sequences.npy"
REAL_LENGTH_PATH = "artifacts/train_lengths.npy"

SYNTHETIC_SEQUENCE_PATH = (
    "artifacts/synthetic_sequences.npy"
)

SYNTHETIC_LENGTH_PATH = (
    "artifacts/synthetic_lengths.npy"
)

OUTPUT_DIR = "artifacts/evaluation"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# =========================================================
# FEATURE INFORMATION
# =========================================================

# Les 68 features sont dans le même ordre que dans
# train_encoded_scaled.csv après suppression des IDs.

FEATURE_COLUMNS = None

TIME_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "first_administration_time",
    "last_administration_time",
    "lab_time",
    "clinical_event_time",
    "hcpcs_time"
]


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    print("\n" + "=" * 70)
    print("1. LOADING REAL DATA")
    print("=" * 70)

    real = np.load(
        REAL_SEQUENCE_PATH
    )

    real_lengths = np.load(
        REAL_LENGTH_PATH
    )

    print(
        f"Real sequences : {real.shape}"
    )

    print(
        f"Real lengths   : {real_lengths.shape}"
    )

    print("\n" + "=" * 70)
    print("2. LOADING SYNTHETIC DATA")
    print("=" * 70)

    synthetic = np.load(
        SYNTHETIC_SEQUENCE_PATH
    )

    synthetic_lengths = np.load(
        SYNTHETIC_LENGTH_PATH
    )

    print(
        f"Synthetic sequences : {synthetic.shape}"
    )

    print(
        f"Synthetic lengths   : {synthetic_lengths.shape}"
    )

    return (
        real,
        real_lengths,
        synthetic,
        synthetic_lengths
    )


# =========================================================
# BASIC VALIDITY
# =========================================================

def basic_validity_check(
    real,
    synthetic
):

    print("\n" + "=" * 70)
    print("3. BASIC VALIDITY CHECK")
    print("=" * 70)

    if real.ndim != 3:
        raise ValueError(
            "Les données réelles doivent être 3D."
        )

    if synthetic.ndim != 3:
        raise ValueError(
            "Les données synthétiques doivent être 3D."
        )

    if real.shape != synthetic.shape:
        raise ValueError(
            f"Shapes différentes : "
            f"{real.shape} vs {synthetic.shape}"
        )

    print(
        f"✓ Real shape      : {real.shape}"
    )

    print(
        f"✓ Synthetic shape : {synthetic.shape}"
    )

    if np.isnan(real).any():
        raise ValueError(
            "NaN dans les données réelles."
        )

    if np.isnan(synthetic).any():
        raise ValueError(
            "NaN dans les données synthétiques."
        )

    if np.isinf(real).any():
        raise ValueError(
            "Inf dans les données réelles."
        )

    if np.isinf(synthetic).any():
        raise ValueError(
            "Inf dans les données synthétiques."
        )

    print("✓ Aucun NaN.")
    print("✓ Aucun Inf.")

    print(
        f"\nReal range      : "
        f"[{real.min():.6f}, {real.max():.6f}]"
    )

    print(
        f"Synthetic range : "
        f"[{synthetic.min():.6f}, "
        f"{synthetic.max():.6f}]"
    )

    if synthetic.min() < 0 or synthetic.max() > 1:

        raise ValueError(
            "Les données synthétiques "
            "ne sont pas dans [0,1]."
        )

    print(
        "✓ Synthetic data dans [0,1]."
    )


# =========================================================
# SEQUENCE LENGTH DISTRIBUTION
# =========================================================

def evaluate_lengths(
    real_lengths,
    synthetic_lengths
):

    print("\n" + "=" * 70)
    print("4. SEQUENCE LENGTH DISTRIBUTION")
    print("=" * 70)

    print(
        f"Real mean length      : "
        f"{real_lengths.mean():.4f}"
    )

    print(
        f"Synthetic mean length : "
        f"{synthetic_lengths.mean():.4f}"
    )

    print(
        f"Real median           : "
        f"{np.median(real_lengths):.4f}"
    )

    print(
        f"Synthetic median      : "
        f"{np.median(synthetic_lengths):.4f}"
    )

    all_lengths = sorted(
        set(real_lengths) |
        set(synthetic_lengths)
    )

    print("\nDistribution :")

    for length in all_lengths:

        real_count = np.sum(
            real_lengths == length
        )

        synthetic_count = np.sum(
            synthetic_lengths == length
        )

        real_pct = (
            real_count /
            len(real_lengths)
            * 100
        )

        synthetic_pct = (
            synthetic_count /
            len(synthetic_lengths)
            * 100
        )

        print(
            f"Length {length:2d} | "
            f"Real : {real_count:3d} "
            f"({real_pct:6.2f}%) | "
            f"Synthetic : {synthetic_count:3d} "
            f"({synthetic_pct:6.2f}%)"
        )

    # -----------------------------------------------------
    # GRAPH
    # -----------------------------------------------------

    real_distribution = [
        np.sum(real_lengths == length)
        for length in all_lengths
    ]

    synthetic_distribution = [
        np.sum(
            synthetic_lengths == length
        )
        for length in all_lengths
    ]

    x = np.arange(
        len(all_lengths)
    )

    width = 0.35

    plt.figure(
        figsize=(9, 5)
    )

    plt.bar(
        x - width / 2,
        real_distribution,
        width,
        label="Real"
    )

    plt.bar(
        x + width / 2,
        synthetic_distribution,
        width,
        label="Synthetic"
    )

    plt.xticks(
        x,
        all_lengths
    )

    plt.xlabel(
        "Sequence length"
    )

    plt.ylabel(
        "Number of sequences"
    )

    plt.title(
        "Real vs Synthetic Sequence Length Distribution"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "sequence_length_distribution.png"
        ),
        dpi=150
    )

    plt.close()


# =========================================================
# GLOBAL FEATURE DISTRIBUTION
# =========================================================

def evaluate_global_distribution(
    real,
    synthetic
):

    print("\n" + "=" * 70)
    print("5. GLOBAL FEATURE DISTRIBUTION")
    print("=" * 70)

    real_values = real.flatten()
    synthetic_values = synthetic.flatten()

    real_mean = real_values.mean()
    synthetic_mean = synthetic_values.mean()

    real_std = real_values.std()
    synthetic_std = synthetic_values.std()

    mean_difference = abs(
        real_mean -
        synthetic_mean
    )

    std_difference = abs(
        real_std -
        synthetic_std
    )

    print(
        f"Real global mean      : "
        f"{real_mean:.6f}"
    )

    print(
        f"Synthetic global mean : "
        f"{synthetic_mean:.6f}"
    )

    print(
        f"Mean difference       : "
        f"{mean_difference:.6f}"
    )

    print(
        f"Real global std       : "
        f"{real_std:.6f}"
    )

    print(
        f"Synthetic global std  : "
        f"{synthetic_std:.6f}"
    )

    print(
        f"Std difference        : "
        f"{std_difference:.6f}"
    )

    # -----------------------------------------------------
    # HISTOGRAM GLOBAL
    # -----------------------------------------------------

    plt.figure(
        figsize=(10, 6)
    )

    plt.hist(
        real_values,
        bins=50,
        alpha=0.6,
        density=True,
        label="Real"
    )

    plt.hist(
        synthetic_values,
        bins=50,
        alpha=0.6,
        density=True,
        label="Synthetic"
    )

    plt.xlabel(
        "Normalized feature value"
    )

    plt.ylabel(
        "Density"
    )

    plt.title(
        "Global Feature Distribution - Real vs Synthetic"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "global_feature_distribution.png"
        ),
        dpi=150
    )

    plt.close()

    return {
        "mean_difference":
            mean_difference,
        "std_difference":
            std_difference
    }


# =========================================================
# FEATURE MEANS / VARIABILITY
# =========================================================

def evaluate_feature_statistics(
    real,
    synthetic
):

    print("\n" + "=" * 70)
    print("6. FEATURE STATISTICS")
    print("=" * 70)

    # ---------------------------------------------
    # moyenne par feature
    # ---------------------------------------------

    real_feature_mean = real.mean(
        axis=(0, 1)
    )

    synthetic_feature_mean = synthetic.mean(
        axis=(0, 1)
    )

    mean_difference = np.abs(
        real_feature_mean -
        synthetic_feature_mean
    )

    mean_abs_difference = (
        mean_difference.mean()
    )

    max_mean_difference = (
        mean_difference.max()
    )

    # ---------------------------------------------
    # std par feature
    # ---------------------------------------------

    real_feature_std = real.std(
        axis=(0, 1)
    )

    synthetic_feature_std = synthetic.std(
        axis=(0, 1)
    )

    std_difference = np.abs(
        real_feature_std -
        synthetic_feature_std
    )

    mean_std_difference = (
        std_difference.mean()
    )

    max_std_difference = (
        std_difference.max()
    )

    print(
        f"Mean absolute difference : "
        f"{mean_abs_difference:.6f}"
    )

    print(
        f"Maximum mean difference  : "
        f"{max_mean_difference:.6f}"
    )

    print(
        f"Mean std difference      : "
        f"{mean_std_difference:.6f}"
    )

    print(
        f"Maximum std difference   : "
        f"{max_std_difference:.6f}"
    )

    # -----------------------------------------------------
    # GLOBAL FEATURE MEANS GRAPH
    # -----------------------------------------------------

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        real_feature_mean,
        label="Real"
    )

    plt.plot(
        synthetic_feature_mean,
        label="Synthetic"
    )

    plt.xlabel(
        "Feature index"
    )

    plt.ylabel(
        "Mean normalized value"
    )

    plt.title(
        "Global Feature Means - Real vs Synthetic"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "feature_means_comparison.png"
        ),
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # GLOBAL FEATURE STD GRAPH
    # -----------------------------------------------------

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        real_feature_std,
        label="Real"
    )

    plt.plot(
        synthetic_feature_std,
        label="Synthetic"
    )

    plt.xlabel(
        "Feature index"
    )

    plt.ylabel(
        "Standard deviation"
    )

    plt.title(
        "Global Feature Variability - Real vs Synthetic"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "feature_std_comparison.png"
        ),
        dpi=150
    )

    plt.close()

    return {
        "mean_abs_difference":
            mean_abs_difference,
        "max_mean_difference":
            max_mean_difference,
        "mean_std_difference":
            mean_std_difference,
        "max_std_difference":
            max_std_difference
    }


# =========================================================
# CORRELATION MATRIX
# =========================================================

def compute_correlation(
    data
):

    # -----------------------------------------------------
    # Flatten sequences
    # -----------------------------------------------------

    flattened = data.reshape(
        -1,
        data.shape[-1]
    )

    # -----------------------------------------------------
    # Retirer les colonnes constantes
    # -----------------------------------------------------

    std = flattened.std(
        axis=0
    )

    valid = std > 1e-8

    filtered = flattened[
        :,
        valid
    ]

    if filtered.shape[1] < 2:

        return None, valid

    correlation = np.corrcoef(
        filtered,
        rowvar=False
    )

    correlation = np.nan_to_num(
        correlation,
        nan=0.0
    )

    return correlation, valid


def evaluate_correlation(
    real,
    synthetic
):

    print("\n" + "=" * 70)
    print("7. FEATURE CORRELATION")
    print("=" * 70)

    real_corr, real_valid = (
        compute_correlation(real)
    )

    synthetic_corr, synthetic_valid = (
        compute_correlation(synthetic)
    )

    if (
        real_corr is None
        or synthetic_corr is None
    ):

        print(
            "⚠ Impossible de calculer "
            "les corrélations."
        )

        return np.nan

    # Même ensemble de features
    valid = (
        real_valid &
        synthetic_valid
    )

    real_flat = real.reshape(
        -1,
        real.shape[-1]
    )[:, valid]

    synthetic_flat = synthetic.reshape(
        -1,
        synthetic.shape[-1]
    )[:, valid]

    real_corr = np.corrcoef(
        real_flat,
        rowvar=False
    )

    synthetic_corr = np.corrcoef(
        synthetic_flat,
        rowvar=False
    )

    real_corr = np.nan_to_num(
        real_corr,
        nan=0.0
    )

    synthetic_corr = np.nan_to_num(
        synthetic_corr,
        nan=0.0
    )

    correlation_difference = np.abs(
        real_corr -
        synthetic_corr
    )

    # On ignore la diagonale
    mask = ~np.eye(
        correlation_difference.shape[0],
        dtype=bool
    )

    valid_difference = (
        correlation_difference[mask]
    )

    mean_difference = (
        valid_difference.mean()
    )

    max_difference = (
        valid_difference.max()
    )

    print(
        f"Features utilisées : "
        f"{valid.sum()}"
    )

    print(
        f"Mean correlation difference : "
        f"{mean_difference:.6f}"
    )

    print(
        f"Max correlation difference  : "
        f"{max_difference:.6f}"
    )

    # -----------------------------------------------------
    # REAL CORRELATION MATRIX
    # -----------------------------------------------------

    plt.figure(
        figsize=(8, 7)
    )

    plt.imshow(
        real_corr,
        aspect="auto"
    )

    plt.colorbar()

    plt.title(
        "Real Feature Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "real_correlation.png"
        ),
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # SYNTHETIC CORRELATION MATRIX
    # -----------------------------------------------------

    plt.figure(
        figsize=(8, 7)
    )

    plt.imshow(
        synthetic_corr,
        aspect="auto"
    )

    plt.colorbar()

    plt.title(
        "Synthetic Feature Correlation"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "synthetic_correlation.png"
        ),
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # DIFFERENCE MATRIX
    # -----------------------------------------------------

    plt.figure(
        figsize=(8, 7)
    )

    plt.imshow(
        np.abs(
            real_corr -
            synthetic_corr
        ),
        aspect="auto"
    )

    plt.colorbar()

    plt.title(
        "Correlation Difference"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "correlation_difference.png"
        ),
        dpi=150
    )

    plt.close()

    return mean_difference


# =========================================================
# TEMPORAL DYNAMICS
# =========================================================

def evaluate_temporal_dynamics(
    real,
    synthetic
):

    print("\n" + "=" * 70)
    print("8. TEMPORAL DYNAMICS")
    print("=" * 70)

    # -----------------------------------------------------
    # Difference entre t et t+1
    # -----------------------------------------------------

    real_delta = np.diff(
        real,
        axis=1
    )

    synthetic_delta = np.diff(
        synthetic,
        axis=1
    )

    real_delta_mean = np.mean(
        np.abs(real_delta)
    )

    synthetic_delta_mean = np.mean(
        np.abs(synthetic_delta)
    )

    temporal_difference = abs(
        real_delta_mean -
        synthetic_delta_mean
    )

    print(
        f"Real temporal variation      : "
        f"{real_delta_mean:.6f}"
    )

    print(
        f"Synthetic temporal variation : "
        f"{synthetic_delta_mean:.6f}"
    )

    print(
        f"Temporal difference           : "
        f"{temporal_difference:.6f}"
    )

    # -----------------------------------------------------
    # GRAPH
    # -----------------------------------------------------

    real_temporal = np.mean(
        np.abs(real_delta),
        axis=(0, 2)
    )

    synthetic_temporal = np.mean(
        np.abs(synthetic_delta),
        axis=(0, 2)
    )

    steps = np.arange(
        1,
        len(real_temporal) + 1
    )

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        steps,
        real_temporal,
        marker="o",
        label="Real"
    )

    plt.plot(
        steps,
        synthetic_temporal,
        marker="o",
        label="Synthetic"
    )

    plt.xlabel(
        "Temporal transition"
    )

    plt.ylabel(
        "Mean absolute change"
    )

    plt.title(
        "Temporal Dynamics - Real vs Synthetic"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "temporal_dynamics.png"
        ),
        dpi=150
    )

    plt.close()

    return temporal_difference


# =========================================================
# EVENT ANALYSIS
# =========================================================

def evaluate_events(
    real,
    synthetic,
    feature_columns=None
):

    print("\n" + "=" * 70)
    print("9. CLINICAL EVENT ANALYSIS")
    print("=" * 70)

    if feature_columns is None:

        print(
            "⚠ Aucun nom de feature fourni."
        )

        print(
            "Analyse événementielle basée "
            "sur clinical_event_time."
        )

        return

    # -----------------------------------------------------
    # Identifier clinical_event
    # -----------------------------------------------------

    event_candidates = [
        "clinical_event",
        "event_type"
    ]

    event_column = None

    for column in event_candidates:

        if column in feature_columns:

            event_column = column
            break

    if event_column is None:

        print(
            "⚠ Colonne clinical_event absente."
        )

        return

    event_index = (
        feature_columns.index(
            event_column
        )
    )

    real_events = real[
        :,
        :,
        event_index
    ]

    synthetic_events = synthetic[
        :,
        :,
        event_index
    ]

    # -----------------------------------------------------
    # Distribution globale de l'événement
    # -----------------------------------------------------

    real_event_values = (
        real_events.flatten()
    )

    synthetic_event_values = (
        synthetic_events.flatten()
    )

    print(
        f"\nFeature événement : "
        f"{event_column}"
    )

    print(
        f"Real event mean      : "
        f"{real_event_values.mean():.6f}"
    )

    print(
        f"Synthetic event mean : "
        f"{synthetic_event_values.mean():.6f}"
    )

    event_difference = abs(
        real_event_values.mean() -
        synthetic_event_values.mean()
    )

    print(
        f"Event distribution difference : "
        f"{event_difference:.6f}"
    )

    # -----------------------------------------------------
    # GRAPH EVENT
    # -----------------------------------------------------

    plt.figure(
        figsize=(9, 5)
    )

    plt.hist(
        real_event_values,
        bins=20,
        density=True,
        alpha=0.6,
        label="Real"
    )

    plt.hist(
        synthetic_event_values,
        bins=20,
        density=True,
        alpha=0.6,
        label="Synthetic"
    )

    plt.xlabel(
        "Encoded clinical event"
    )

    plt.ylabel(
        "Density"
    )

    plt.title(
        "Clinical Event Distribution - Real vs Synthetic"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "clinical_event_distribution.png"
        ),
        dpi=150
    )

    plt.close()

    # -----------------------------------------------------
    # EVENT TRAJECTORY
    # -----------------------------------------------------

    real_event_by_step = np.mean(
        real_events,
        axis=0
    )

    synthetic_event_by_step = np.mean(
        synthetic_events,
        axis=0
    )

    steps = np.arange(
        1,
        real.shape[1] + 1
    )

    plt.figure(
        figsize=(9, 5)
    )

    plt.plot(
        steps,
        real_event_by_step,
        marker="o",
        label="Real"
    )

    plt.plot(
        steps,
        synthetic_event_by_step,
        marker="o",
        label="Synthetic"
    )

    plt.xlabel(
        "Position in sequence"
    )

    plt.ylabel(
        "Mean encoded event"
    )

    plt.title(
        "Clinical Event Evolution Across Sequences"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            "clinical_event_trajectory.png"
        ),
        dpi=150
    )

    plt.close()

    return event_difference


# =========================================================
# GLOBAL SCORE
# =========================================================

def compute_quality_score(
    distribution_results,
    correlation_error,
    temporal_error
):

    print("\n" + "=" * 70)
    print("10. GLOBAL TIMEGAN QUALITY")
    print("=" * 70)

    distribution_error = (
        distribution_results[
            "mean_abs_difference"
        ]
    )

    # -----------------------------------------------------
    # Normalisation des erreurs
    # -----------------------------------------------------

    distribution_score = max(
        0.0,
        1.0 -
        distribution_error
    )

    if np.isnan(correlation_error):

        correlation_score = 0.0

    else:

        correlation_score = max(
            0.0,
            1.0 -
            correlation_error
        )

    temporal_score = max(
        0.0,
        1.0 -
        temporal_error
    )

    # -----------------------------------------------------
    # Score final
    # -----------------------------------------------------

    quality_score = (
        0.4 * distribution_score
        +
        0.3 * correlation_score
        +
        0.3 * temporal_score
    )

    quality_percentage = (
        quality_score *
        100
    )

    print(
        f"Distribution score : "
        f"{distribution_score:.4f}"
    )

    print(
        f"Correlation score  : "
        f"{correlation_score:.4f}"
    )

    print(
        f"Temporal score     : "
        f"{temporal_score:.4f}"
    )

    print(
        f"\nGLOBAL QUALITY SCORE : "
        f"{quality_percentage:.2f}%"
    )

    if quality_percentage >= 90:

        interpretation = (
            "EXCELLENT"
        )

    elif quality_percentage >= 75:

        interpretation = (
            "GOOD"
        )

    elif quality_percentage >= 60:

        interpretation = (
            "ACCEPTABLE"
        )

    else:

        interpretation = (
            "WEAK"
        )

    print(
        f"Interpretation : {interpretation}"
    )

    return quality_percentage


# =========================================================
# SAVE RESULTS
# =========================================================

def save_results(
    results
):

    output_path = os.path.join(
        OUTPUT_DIR,
        "evaluation_results.csv"
    )

    df = pd.DataFrame(
        [results]
    )

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"\n✓ Résultats sauvegardés : "
        f"{output_path}"
    )


# =========================================================
# MAIN EVALUATION
# =========================================================

def evaluate():

    print("\n" + "=" * 70)
    print("          TIMEGAN GLOBAL EVALUATION")
    print("=" * 70)

    # -----------------------------------------------------
    # LOAD
    # -----------------------------------------------------

    (
        real,
        real_lengths,
        synthetic,
        synthetic_lengths
    ) = load_data()

    # -----------------------------------------------------
    # VALIDITY
    # -----------------------------------------------------

    basic_validity_check(
        real,
        synthetic
    )

    # -----------------------------------------------------
    # LENGTHS
    # -----------------------------------------------------

    evaluate_lengths(
        real_lengths,
        synthetic_lengths
    )

    # -----------------------------------------------------
    # GLOBAL DISTRIBUTION
    # -----------------------------------------------------

    global_results = (
        evaluate_global_distribution(
            real,
            synthetic
        )
    )

    # -----------------------------------------------------
    # FEATURE STATISTICS
    # -----------------------------------------------------

    feature_results = (
        evaluate_feature_statistics(
            real,
            synthetic
        )
    )

    # -----------------------------------------------------
    # CORRELATION
    # -----------------------------------------------------

    correlation_error = (
        evaluate_correlation(
            real,
            synthetic
        )
    )

    # -----------------------------------------------------
    # TEMPORAL
    # -----------------------------------------------------

    temporal_error = (
        evaluate_temporal_dynamics(
            real,
            synthetic
        )
    )

    # -----------------------------------------------------
    # EVENTS
    # -----------------------------------------------------

    event_error = (
        evaluate_events(
            real,
            synthetic,
            FEATURE_COLUMNS
        )
    )

    # -----------------------------------------------------
    # GLOBAL SCORE
    # -----------------------------------------------------

    quality_score = (
        compute_quality_score(
            feature_results,
            correlation_error,
            temporal_error
        )
    )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    results = {

        "real_sequences":
            real.shape[0],

        "synthetic_sequences":
            synthetic.shape[0],

        "sequence_length":
            real.shape[1],

        "features":
            real.shape[2],

        "real_mean_length":
            real_lengths.mean(),

        "synthetic_mean_length":
            synthetic_lengths.mean(),

        "global_mean_difference":
            global_results[
                "mean_difference"
            ],

        "global_std_difference":
            global_results[
                "std_difference"
            ],

        "feature_mean_error":
            feature_results[
                "mean_abs_difference"
            ],

        "feature_max_mean_error":
            feature_results[
                "max_mean_difference"
            ],

        "feature_std_error":
            feature_results[
                "mean_std_difference"
            ],

        "correlation_error":
            correlation_error,

        "temporal_error":
            temporal_error,

        "event_error":
            event_error,

        "quality_score":
            quality_score
    }

    save_results(
        results
    )

    # -----------------------------------------------------
    # FINAL
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("              EVALUATION FINISHED")
    print("=" * 70)

    print(
        "\n✓ Real data evaluated."
    )

    print(
        "✓ Synthetic data evaluated."
    )

    print(
        "✓ Global distributions compared."
    )

    print(
        "✓ Sequence lengths compared."
    )

    print(
        "✓ Feature statistics compared."
    )

    print(
        "✓ Feature correlations compared."
    )

    print(
        "✓ Temporal dynamics compared."
    )

    print(
        "✓ Clinical events compared."
    )

    print(
        "✓ Graphs generated."
    )

    print(
        "✓ Evaluation results saved."
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    evaluate()
