ID_COLUMNS=["subject_id","hadm_id"]

#variables temporelles

TIME_COLUMNS=["prescription_starttime",
            "prescription_stoptime",
            "first_administration_time",
            "last_administration_time",
            "lab_time",
            "clinical_event_time",
            "hcpcs_time"]

#variables categorielles

CATEGORICAL_COLUMNS = [
    "first_careunit",
    "last_careunit",
    "first_service",
    "last_service",
    "primary_hcpcs",
    "clinical_event"
]

# Variables numériques
NUMERICAL_COLUMNS = [
    "anchor_age",
    "nb_diagnoses",
    "nb_chronic_diseases",
    "nb_procedures",
    "nb_prescriptions",
    "prescription_duration",
    "nb_routes",
    "nb_medication_administrations",
    "nb_transfers",
    "total_transfer_duration",
    "nb_service_diff",   
    "nb_lab_events",
    "nb_abnormal_results",
    "nb_priority_tests",
    "nb_renal_function_tests",
    "nb_electrolytes_tests",
    "nb_hematology_tests",
    "nb_coagulation_tests" , 
    "nb_liver_function_tests",
    "nb_infection_tests",
    "nb_metabolism_tests",    
    "nb_hcpcs",
    "event_order"
]

# Colonnes binaires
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
TIMEGAN_COLUMNS = (
    NUMERICAL_COLUMNS
    + BINARY_COLUMNS
    + CATEGORICAL_COLUMNS
)