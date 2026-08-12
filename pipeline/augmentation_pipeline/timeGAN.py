import torch
import torch.nn as nn

from config import (
    HIDDEN_DIM,
    LATENT_DIM,
    NUM_LAYERS,
    DROPOUT
)


# =========================================================
# EMBEDDER
# =========================================================

class Embedder(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            LATENT_DIM
        )

        self.activation = nn.Sigmoid()

    def forward(self, x):

        h, _ = self.lstm(x)

        h = self.fc(h)

        h = self.activation(h)

        return h


# =========================================================
# RECOVERY
# =========================================================

class Recovery(nn.Module):

    def __init__(self, output_dim):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=LATENT_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            output_dim
        )

        self.activation = nn.Sigmoid()

    def forward(self, h):

        x, _ = self.lstm(h)

        x = self.fc(x)

        x = self.activation(x)

        return x


# =========================================================
# GENERATOR
# =========================================================

class Generator(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=LATENT_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            LATENT_DIM
        )

        self.activation = nn.Sigmoid()

    def forward(self, z):

        h, _ = self.lstm(z)

        h = self.fc(h)

        h = self.activation(h)

        return h


# =========================================================
# SUPERVISOR
# =========================================================

class Supervisor(nn.Module):

    def __init__(self):

        super().__init__()

        supervisor_layers = max(
            1,
            NUM_LAYERS - 1
        )

        self.lstm = nn.LSTM(
            input_size=LATENT_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=supervisor_layers,
            batch_first=True,
            dropout=(
                DROPOUT
                if supervisor_layers > 1
                else 0.0
            )
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            LATENT_DIM
        )

        self.activation = nn.Sigmoid()

    def forward(self, h):

        h_hat, _ = self.lstm(h)

        h_hat = self.fc(h_hat)

        h_hat = self.activation(h_hat)

        return h_hat


# =========================================================
# DISCRIMINATOR
# =========================================================

class Discriminator(nn.Module):

    def __init__(self):

        super().__init__()

        self.lstm = nn.LSTM(
            input_size=LATENT_DIM,
            hidden_size=HIDDEN_DIM,
            num_layers=NUM_LAYERS,
            batch_first=True,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0
        )

        self.fc = nn.Linear(
            HIDDEN_DIM,
            1
        )

        self.activation = nn.Sigmoid()

    def forward(self, h):

        y, _ = self.lstm(h)

        y = self.fc(y)

        y = self.activation(y)

        return y


# =========================================================
# TIMEGAN
# =========================================================

class TimeGAN(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        # Dimension réelle des features
        self.input_dim = input_dim

        # -------------------------------------------------
        # Embedder
        # input : 187
        # output : LATENT_DIM
        # -------------------------------------------------

        self.embedder = Embedder(
            input_dim=input_dim
        )

        # -------------------------------------------------
        # Recovery
        # input : LATENT_DIM
        # output : 187
        # -------------------------------------------------

        self.recovery = Recovery(
            output_dim=input_dim
        )

        # -------------------------------------------------
        # Generator
        # noise -> latent representation
        # -------------------------------------------------

        self.generator = Generator()

        # -------------------------------------------------
        # Supervisor
        # latent -> latent
        # -------------------------------------------------

        self.supervisor = Supervisor()

        # -------------------------------------------------
        # Discriminator
        # latent -> real/fake
        # -------------------------------------------------

        self.discriminator = Discriminator()