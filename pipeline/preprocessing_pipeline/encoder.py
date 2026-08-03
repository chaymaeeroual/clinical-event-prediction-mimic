import joblib
import pandas as pd

from sklearn.preprocessing import LabelEncoder

from config import CATEGORICAL_COLUMNS


class DataEncoder:

    def __init__(self):

        self.encoders = {}

    # Apprentissage

    def fit(self, dataframe):

        for column in CATEGORICAL_COLUMNS:

            encoder = LabelEncoder()

            dataframe[column] = dataframe[column].fillna("Unknown").astype(str)

            encoder.fit(dataframe[column])

            self.encoders[column] = encoder

        return self

    # Transformation

    def transform(self, dataframe):

        dataframe = dataframe.copy()

        for column in CATEGORICAL_COLUMNS:

            dataframe[column] = dataframe[column].fillna("Unknown").astype(str)

            encoder = self.encoders[column]

            dataframe[column] = dataframe[column].apply(
                lambda x: x if x in encoder.classes_ else "Unknown"
            )

            if "Unknown" not in encoder.classes_:

                encoder.classes_ = list(encoder.classes_) + ["Unknown"]

            dataframe[column] = encoder.transform(dataframe[column])

        return dataframe

    # ==========================
    # Fit + Transform
    # ==========================

    def fit_transform(self, dataframe):

        self.fit(dataframe)

        return self.transform(dataframe)

    # ==========================
    # Sauvegarde
    # ==========================

    def save(self, path):

        joblib.dump(self.encoders, path)

    # ==========================
    # Chargement
    # ==========================

    def load(self, path):

        self.encoders = joblib.load(path)