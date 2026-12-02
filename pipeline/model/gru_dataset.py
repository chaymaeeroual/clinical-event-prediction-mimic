# ============================================================
# gru_dataset.py
#
# Dataset PyTorch
#
# Entrées :
#   X          : (N, 5, 68)
#   mask       : (N, 5)
#
# Targets :
#   y_event    : prochain événement (0..5)
#   y_time_class : intervalle temporel (0..6)
#
# ============================================================

import numpy as np
import torch
from torch.utils.data import Dataset


class ClinicalSequenceDataset(Dataset):

    def __init__(
        self,
        x_path,
        y_event_path,
        y_time_class_path,
        mask_path
    ):

        # ----------------------------------------------------
        # LOAD
        # ----------------------------------------------------

        self.X = np.load(x_path)
        self.y_event = np.load(y_event_path)
        self.y_time_class = np.load(y_time_class_path)
        self.mask = np.load(mask_path)

        # ----------------------------------------------------
        # SHAPES
        # ----------------------------------------------------

        if self.X.ndim != 3:
            raise ValueError(
                f"X doit être 3D. Reçu : {self.X.shape}"
            )

        if self.X.shape[1] != 5:
            raise ValueError(
                f"Sequence length incorrect : "
                f"{self.X.shape[1]} au lieu de 5"
            )

        if self.X.shape[2] != 68:
            raise ValueError(
                f"Nombre de features incorrect : "
                f"{self.X.shape[2]} au lieu de 68"
            )

        if self.y_event.ndim != 1:
            raise ValueError(
                f"y_event doit être 1D : "
                f"{self.y_event.shape}"
            )

        if self.y_time_class.ndim != 1:
            raise ValueError(
                f"y_time_class doit être 1D : "
                f"{self.y_time_class.shape}"
            )

        if self.mask.ndim != 2:
            raise ValueError(
                f"mask doit être 2D : "
                f"{self.mask.shape}"
            )

        n = self.X.shape[0]

        if len(self.y_event) != n:
            raise ValueError(
                "X et y_event non alignés."
            )

        if len(self.y_time_class) != n:
            raise ValueError(
                "X et y_time_class non alignés."
            )

        if self.mask.shape[0] != n:
            raise ValueError(
                "X et mask non alignés."
            )

        if self.mask.shape[1] != 5:
            raise ValueError(
                "mask doit avoir 5 timesteps."
            )

        # ----------------------------------------------------
        # TYPES
        # ----------------------------------------------------

        self.X = self.X.astype(np.float32)

        self.y_event = self.y_event.astype(np.int64)

        self.y_time_class = (
            self.y_time_class.astype(np.int64)
        )

        self.mask = self.mask.astype(np.float32)

        # ----------------------------------------------------
        # EVENT CLASSES
        # ----------------------------------------------------

        events = np.unique(self.y_event)

        print(
            f"Événements présents : {events}"
        )

        if not np.all(
            np.isin(events, [0, 1, 2, 3, 4, 5])
        ):
            raise ValueError(
                f"Classes événements invalides : {events}"
            )

        # ----------------------------------------------------
        # TIME CLASSES
        # ----------------------------------------------------

        time_classes = np.unique(
            self.y_time_class
        )

        print(
            f"Classes temps présentes : "
            f"{time_classes}"
        )

        if not np.all(
            np.isin(
                time_classes,
                [0, 1, 2, 3, 4, 5, 6]
            )
        ):
            raise ValueError(
                f"Classes temps invalides : "
                f"{time_classes}"
            )

        # ----------------------------------------------------
        # MASK
        # ----------------------------------------------------

        unique_mask = np.unique(self.mask)

        if not np.all(
            np.isin(unique_mask, [0.0, 1.0])
        ):
            raise ValueError(
                f"Mask invalide : {unique_mask}"
            )

        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        print(
            f"Dataset chargé : {len(self.X)} séquences"
        )

        print(
            f"X             : {self.X.shape}"
        )

        print(
            f"y_event       : {self.y_event.shape}"
        )

        print(
            f"y_time_class  : {self.y_time_class.shape}"
        )

        print(
            f"mask          : {self.mask.shape}"
        )

    def __len__(self):

        return len(self.X)

    def __getitem__(self, index):

        return (
            torch.from_numpy(
                self.X[index]
            ),

            torch.tensor(
                self.y_event[index],
                dtype=torch.long
            ),

            torch.tensor(
                self.y_time_class[index],
                dtype=torch.long
            ),

            torch.from_numpy(
                self.mask[index]
            )
        )