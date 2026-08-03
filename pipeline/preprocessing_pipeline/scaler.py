import joblib

from sklearn.preprocessing import MinMaxScaler

from config import NUMERICAL_COLUMNS


class DataScaler:

    def __init__(self):

        self.scaler = MinMaxScaler()

    # ======================================
    # Apprentissage
    # ======================================

    def fit(self, dataframe):

        self.scaler.fit(
            dataframe[NUMERICAL_COLUMNS]
        )

        return self

    # ======================================
    # Transformation
    # ======================================

    def transform(self, dataframe):

        dataframe = dataframe.copy()

        dataframe[NUMERICAL_COLUMNS] = self.scaler.transform(
            dataframe[NUMERICAL_COLUMNS]
        )

        return dataframe

    # ======================================
    # Fit + Transform
    # ======================================

    def fit_transform(self, dataframe):

        dataframe = dataframe.copy()

        dataframe[NUMERICAL_COLUMNS] = self.scaler.fit_transform(
            dataframe[NUMERICAL_COLUMNS]
        )

        return dataframe

    # ======================================
    # Sauvegarde
    # ======================================

    def save(self, path):

        joblib.dump(
            self.scaler,
            path
        )

    # ======================================
    # Chargement
    # ======================================

    def load(self, path):

        self.scaler = joblib.load(path)

        return self