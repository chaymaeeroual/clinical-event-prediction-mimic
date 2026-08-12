from sklearn.model_selection import train_test_split
import pandas as pd

# Charger le dataset fusionné
dataset = pd.read_csv("data/clinical_dataset.csv")

# Liste des patients
subjects = dataset["subject_id"].drop_duplicates()

# Train (60%)
train_subjects, temp_subjects = train_test_split(
    subjects,
    test_size=0.40,
    random_state=42,
    shuffle=True
)

# Validation (20%) et Test (20%)
valid_subjects, test_subjects = train_test_split(
    temp_subjects,
    test_size=0.50,
    random_state=42,
    shuffle=True
)

# Création des ensembles
train = dataset[dataset["subject_id"].isin(train_subjects)]
validation = dataset[dataset["subject_id"].isin(valid_subjects)]
test = dataset[dataset["subject_id"].isin(test_subjects)]
train_df = train.copy()

# # Vérification
# print("Train :", train["subject_id"].nunique(), "patients")
# print("Validation :", validation["subject_id"].nunique(), "patients")
# print("Test :", test["subject_id"].nunique(), "patients")

# Sauvegarde
train.to_csv("data/split/train.csv", index=False)
validation.to_csv("data/split/validation.csv", index=False)
test.to_csv("data/split/test.csv", index=False)
assert set(train["subject_id"]).isdisjoint(validation["subject_id"])
assert set(train["subject_id"]).isdisjoint(test["subject_id"])
assert set(validation["subject_id"]).isdisjoint(test["subject_id"])
