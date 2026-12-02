from pathlib import Path


# ============================================================
# BASE DIRECTORIES
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data"
ARTIFACT_DIR = BASE_DIR / "artifacts"


# ============================================================
# ORIGINAL DATA
# ============================================================

TRAIN_PATH = (
    DATA_DIR
    / "processed"
    / "final_data_equilibre.csv"
)

VALIDATION_PATH = (
    DATA_DIR
    / "split"
    / "validation.csv"
)

TEST_PATH = (
    DATA_DIR
    / "split"
    / "test.csv"
)


# ============================================================
# PREPROCESSED VALIDATION / TEST
# ============================================================

PROCESSED_VALIDATION_TEST_DIR = (
    DATA_DIR / "processed_validation_test"
)

PROCESSED_VALIDATION_TEST_DIR.mkdir(
    parents=True,
    exist_ok=True
)

VALIDATION_PREPROCESSED_PATH = (
    PROCESSED_VALIDATION_TEST_DIR
    / "validation_preprocessed.csv"
)

TEST_PREPROCESSED_PATH = (
    PROCESSED_VALIDATION_TEST_DIR
    / "test_preprocessed.csv"
)


# ============================================================
# ARTIFACTS
# ============================================================

ENCODER_PATH = (
    ARTIFACT_DIR / "encoder.pkl"
)

SCALER_PATH = (
    ARTIFACT_DIR / "scaler.pkl"
)


# ============================================================
# IDS
# ============================================================

ID_COLUMNS = [
    "subject_id",
    "hadm_id"
]


# ============================================================
# TIME COLUMNS
# ============================================================

TIME_COLUMNS = [
    "prescription_starttime",
    "prescription_stoptime",
    "first_administration_time",
    "last_administration_time",
    "lab_time",
    "clinical_event_time",
    "hcpcs_time"
]

TIME_TARGET = "clinical_event_time"


# ============================================================
# CATEGORICAL COLUMNS
# ============================================================

CATEGORICAL_COLUMNS = [
    "first_careunit",
    "last_careunit",
    "first_service",
    "last_service",
    "primary_hcpcs",
    "clinical_event"
]


# ============================================================
# TARGETS
# ============================================================

EVENT_TARGET = "clinical_event"

TIME_TARGET = "clinical_event_time"


# ============================================================
# FEATURES
# ============================================================

EXPECTED_TOTAL_COLUMNS = 70

EXPECTED_FEATURE_COLUMNS = 68

EXCLUDE_FROM_FEATURES = [
    "subject_id",
    "hadm_id"
]


# ============================================================
# NON-SCALED TARGET COLUMNS
# ============================================================

NON_SCALED_COLUMNS = [
    "clinical_event",
    "clinical_event_time"
]


# ============================================================
# SEQUENCE
# ============================================================

SEQUENCE_LENGTH = 5

PADDING_VALUE = 0.0

USE_MASK = True


# ============================================================
# OUTPUT SEQUENCES
# ============================================================

SEQUENCE_OUTPUT_DIR = (
    DATA_DIR / "sequences"
)

SEQUENCE_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# TRAIN
# ============================================================

TRAIN_X_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "X_train.npy"
)

TRAIN_EVENT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_event_train.npy"
)

TRAIN_TIME_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_time_train.npy"
)

TRAIN_SUBJECT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "subject_ids_train.npy"
)

TRAIN_HADM_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "hadm_ids_train.npy"
)


# ============================================================
# VALIDATION
# ============================================================

VALIDATION_X_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "X_validation.npy"
)

VALIDATION_EVENT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_event_validation.npy"
)

VALIDATION_TIME_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_time_validation.npy"
)

VALIDATION_SUBJECT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "subject_ids_validation.npy"
)

VALIDATION_HADM_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "hadm_ids_validation.npy"
)


# ============================================================
# TEST
# ============================================================

TEST_X_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "X_test.npy"
)

TEST_EVENT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_event_test.npy"
)

TEST_TIME_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "y_time_test.npy"
)

TEST_SUBJECT_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "subject_ids_test.npy"
)

TEST_HADM_OUTPUT = (
    SEQUENCE_OUTPUT_DIR / "hadm_ids_test.npy"
)


# ============================================================
# GRU
# ============================================================

GRU_HIDDEN_DIM = 64

GRU_NUM_LAYERS = 2

GRU_DROPOUT = 0.2


# ============================================================
# LSTM
# ============================================================

LSTM_HIDDEN_DIM = 64

LSTM_NUM_LAYERS = 2

LSTM_DROPOUT = 0.2


# ============================================================
# TCN
# ============================================================

TCN_CHANNELS = [
    64,
    64,
    64
]

TCN_KERNEL_SIZE = 3

TCN_DROPOUT = 0.2


# ============================================================
# TRAINING
# ============================================================

LEARNING_RATE = 0.001

BATCH_SIZE = 32

EPOCHS = 50

PATIENCE = 10

RANDOM_STATE = 42


# ============================================================
# DEVICE
# ============================================================

DEVICE = "cpu"