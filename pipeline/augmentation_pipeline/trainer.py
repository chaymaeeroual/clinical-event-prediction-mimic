import os

import torch
import torch.optim as optim

from config import (
    DEVICE,
    LEARNING_RATE,
    EPOCHS
)

from dataset import create_dataloader
from timeGAN import TimeGAN

from losses import (
    reconstruction_loss,
    supervisor_loss,
    generator_loss,
    discriminator_loss,
    moment_loss
)


# =========================================================
# TIMEGAN TRAINER
# =========================================================

class TimeGANTrainer:

    def __init__(self):

        self.device = DEVICE

        # =================================================
        # DATASET
        # =================================================

        print("\n========== LOADING DATASET ==========")

        self.dataloader = create_dataloader(
            shuffle=True,
            drop_last=False
        )

        # =================================================
        # DETECTION AUTOMATIQUE DES DIMENSIONS
        # =================================================

        first_batch = next(
            iter(self.dataloader)
        )

        # Dataset retourne :
        #
        # sequence
        # lengths
        # mask
        #
        x, lengths, mask = first_batch

        self.sequence_length = x.shape[1]
        self.feature_dim = x.shape[2]

        # =================================================
        # DATA INFORMATION
        # =================================================

        print("\n========== DATA INFORMATION ==========")

        print(
            "Sequences shape :",
            x.shape
        )

        print(
            "Lengths shape   :",
            lengths.shape
        )

        print(
            "Mask shape      :",
            mask.shape
        )

        print(
            "Sequence length :",
            self.sequence_length
        )

        print(
            "Feature dimension :",
            self.feature_dim
        )

        # =================================================
        # VERIFICATION FEATURES
        # =================================================

        if self.feature_dim != 68:

            raise ValueError(
                "\nERREUR : TimeGAN doit recevoir "
                "exactement 68 features.\n"
                f"Features reçues : {self.feature_dim}"
            )

        print(
            "✓ 68 features détectées."
        )

        # =================================================
        # VERIFICATION SEQUENCE LENGTH
        # =================================================

        if self.sequence_length != 5:

            raise ValueError(
                "\nERREUR : la longueur maximale "
                "doit être 5.\n"
                f"Longueur reçue : {self.sequence_length}"
            )

        print(
            "✓ Sequence length = 5."
        )

        # =================================================
        # VERIFICATION MASK
        # =================================================

        unique_mask = torch.unique(mask)

        print(
            "Unique mask values :",
            unique_mask
        )

        if not torch.all(
            (unique_mask == 0)
            |
            (unique_mask == 1)
        ):

            raise ValueError(
                "Le mask doit contenir uniquement "
                "les valeurs 0 et 1."
            )

        print(
            "✓ Mask valide."
        )

        # =================================================
        # VERIFICATION DATA
        # =================================================

        if not torch.isfinite(x).all():

            raise ValueError(
                "Les séquences contiennent "
                "NaN ou Inf."
            )

        print(
            "✓ Aucune valeur NaN / Inf."
        )

        # =================================================
        # VERIFICATION RANGE
        # =================================================

        min_value = x.min().item()
        max_value = x.max().item()

        print(
            "Sequence min :",
            min_value
        )

        print(
            "Sequence max :",
            max_value
        )

        if min_value < 0.0:

            raise ValueError(
                "Une valeur inférieure à 0 "
                "est présente dans les données."
            )

        if max_value > 1.0:

            raise ValueError(
                "Une valeur supérieure à 1 "
                "est présente dans les données."
            )

        print(
            "✓ Toutes les features sont dans [0, 1]."
        )

        # =================================================
        # TIMEGAN
        # =================================================

        print(
            "\n========== INITIALIZING TIMEGAN =========="
        )

        self.model = TimeGAN(
            input_dim=self.feature_dim
        ).to(
            self.device
        )

        print(
            "TimeGAN input dimension :",
            self.feature_dim
        )

        print(
            "Device :",
            self.device
        )

        # =================================================
        # OPTIMIZER EMBEDDER + RECOVERY
        # =================================================

        self.optimizer_er = optim.Adam(
            list(
                self.model.embedder.parameters()
            )
            +
            list(
                self.model.recovery.parameters()
            ),
            lr=LEARNING_RATE
        )

        # =================================================
        # OPTIMIZER GENERATOR + SUPERVISOR
        # =================================================

        self.optimizer_gs = optim.Adam(
            list(
                self.model.generator.parameters()
            )
            +
            list(
                self.model.supervisor.parameters()
            ),
            lr=LEARNING_RATE
        )

        # =================================================
        # OPTIMIZER DISCRIMINATOR
        # =================================================

        self.optimizer_d = optim.Adam(
            self.model.discriminator.parameters(),
            lr=LEARNING_RATE
        )

        # =================================================
        # OPTIMIZER SUPERVISOR
        # =================================================

        self.optimizer_s = optim.Adam(
            self.model.supervisor.parameters(),
            lr=LEARNING_RATE
        )

        print(
            "\n✓ Optimizers initialized."
        )

        print(
            "✓ Trainer initialized successfully."
        )


    # =====================================================
    # PHASE 1
    # EMBEDDER + RECOVERY
    # =====================================================

    def train_embedder(self):

        print("\n")
        print("=" * 70)
        print("PHASE 1 : EMBEDDER + RECOVERY")
        print("=" * 70)

        self.model.train()

        for epoch in range(EPOCHS):

            epoch_loss = 0.0

            for x, lengths, mask in self.dataloader:

                x = x.to(
                    self.device
                )

                mask = mask.to(
                    self.device
                )

                # -----------------------------------------
                # Reset gradients
                # -----------------------------------------

                self.optimizer_er.zero_grad()

                # -----------------------------------------
                # EMBEDDER
                # -----------------------------------------

                h = self.model.embedder(
                    x
                )

                # -----------------------------------------
                # RECOVERY
                # -----------------------------------------

                x_tilde = self.model.recovery(
                    h
                )

                # -----------------------------------------
                # RECONSTRUCTION LOSS
                # -----------------------------------------

                loss = reconstruction_loss(
                    x,
                    x_tilde,
                    mask
                )

                # -----------------------------------------
                # BACKPROPAGATION
                # -----------------------------------------

                loss.backward()

                # -----------------------------------------
                # GRADIENT CLIPPING
                # -----------------------------------------

                torch.nn.utils.clip_grad_norm_(
                    list(
                        self.model.embedder.parameters()
                    )
                    +
                    list(
                        self.model.recovery.parameters()
                    ),
                    max_norm=1.0
                )

                # -----------------------------------------
                # UPDATE
                # -----------------------------------------

                self.optimizer_er.step()

                epoch_loss += loss.item()

            epoch_loss /= len(
                self.dataloader
            )

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"| Reconstruction Loss : "
                f"{epoch_loss:.6f}"
            )

        print(
            "\n✓ Phase 1 terminée."
        )


    # =====================================================
    # PHASE 2
    # SUPERVISOR
    # =====================================================

    def train_supervisor(self):

        print("\n")
        print("=" * 70)
        print("PHASE 2 : SUPERVISOR")
        print("=" * 70)

        self.model.train()

        # =================================================
        # EMBEDDER FROZEN
        # =================================================

        self.model.embedder.eval()

        for parameter in self.model.embedder.parameters():

            parameter.requires_grad = False

        # =================================================
        # TRAIN SUPERVISOR
        # =================================================

        for epoch in range(EPOCHS):

            epoch_loss = 0.0

            for x, lengths, mask in self.dataloader:

                x = x.to(
                    self.device
                )

                mask = mask.to(
                    self.device
                )

                # -----------------------------------------
                # RESET GRADIENTS
                # -----------------------------------------

                self.optimizer_s.zero_grad()

                # -----------------------------------------
                # REAL EMBEDDING
                # -----------------------------------------

                with torch.no_grad():

                    h = self.model.embedder(
                        x
                    )

                # -----------------------------------------
                # SUPERVISOR
                # -----------------------------------------

                h_hat = self.model.supervisor(
                    h
                )

                # -----------------------------------------
                # SUPERVISOR LOSS
                # -----------------------------------------

                loss = supervisor_loss(
                    h,
                    h_hat,
                    mask
                )

                # -----------------------------------------
                # BACKPROPAGATION
                # -----------------------------------------

                loss.backward()

                # -----------------------------------------
                # GRADIENT CLIPPING
                # -----------------------------------------

                torch.nn.utils.clip_grad_norm_(
                    self.model.supervisor.parameters(),
                    max_norm=1.0
                )

                # -----------------------------------------
                # UPDATE
                # -----------------------------------------

                self.optimizer_s.step()

                epoch_loss += loss.item()

            epoch_loss /= len(
                self.dataloader
            )

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"| Supervisor Loss : "
                f"{epoch_loss:.6f}"
            )

        # =================================================
        # UNFREEZE EMBEDDER
        # =================================================

        for parameter in self.model.embedder.parameters():

            parameter.requires_grad = True

        print(
            "\n✓ Phase 2 terminée."
        )


    # =====================================================
    # PHASE 3
    # JOINT TRAINING
    # =====================================================

    def train_joint(self):

        print("\n")
        print("=" * 70)
        print("PHASE 3 : JOINT TRAINING")
        print("=" * 70)

        self.model.train()

        for epoch in range(EPOCHS):

            g_epoch_loss = 0.0
            d_epoch_loss = 0.0

            for x, lengths, mask in self.dataloader:

                x = x.to(
                    self.device
                )

                mask = mask.to(
                    self.device
                )

                batch_size = x.size(0)
                seq_len = x.size(1)

                # =================================================
                # NOISE
                # =================================================

                noise_dim = (
                    self.model.generator
                    .lstm
                    .input_size
                )

                z = torch.rand(
                    batch_size,
                    seq_len,
                    noise_dim,
                    device=self.device
                )

                # =================================================
                # GENERATOR + SUPERVISOR
                # =================================================

                self.optimizer_gs.zero_grad()

                # -----------------------------------------
                # REAL EMBEDDING
                # -----------------------------------------

                h_real = self.model.embedder(
                    x
                )

                # -----------------------------------------
                # GENERATOR
                # -----------------------------------------

                e_hat = self.model.generator(
                    z
                )

                # -----------------------------------------
                # SUPERVISOR
                # -----------------------------------------

                h_fake = self.model.supervisor(
                    e_hat
                )

                # -----------------------------------------
                # RECOVERY
                # -----------------------------------------

                x_fake = self.model.recovery(
                    h_fake
                )

                # -----------------------------------------
                # DISCRIMINATOR
                # -----------------------------------------

                y_fake = self.model.discriminator(
                    h_fake
                )

                # -----------------------------------------
                # SUPERVISOR ON REAL DATA
                # -----------------------------------------

                h_supervise = (
                    self.model.supervisor(
                        h_real
                    )
                )

                # =================================================
                # LOSSES
                # =================================================

                loss_adv = generator_loss(
                    y_fake,
                    mask
                )

                loss_sup = supervisor_loss(
                    h_real,
                    h_supervise,
                    mask
                )

                loss_moment = moment_loss(
                    x,
                    x_fake,
                    mask
                )

                # =================================================
                # GENERATOR LOSS
                # =================================================

                g_loss = (
                    loss_adv
                    +
                    100.0 * loss_sup
                    +
                    10.0 * loss_moment
                )

                # =================================================
                # BACKPROPAGATION
                # =================================================

                g_loss.backward()

                # =================================================
                # GRADIENT CLIPPING
                # =================================================

                torch.nn.utils.clip_grad_norm_(
                    list(
                        self.model.generator.parameters()
                    )
                    +
                    list(
                        self.model.supervisor.parameters()
                    ),
                    max_norm=1.0
                )

                # =================================================
                # UPDATE GENERATOR
                # =================================================

                self.optimizer_gs.step()

                g_epoch_loss += (
                    g_loss.item()
                )

                # =================================================
                # DISCRIMINATOR
                # =================================================

                self.optimizer_d.zero_grad()

                # -----------------------------------------
                # REAL LATENT
                # -----------------------------------------

                with torch.no_grad():

                    h_real_detached = (
                        self.model.embedder(
                            x
                        )
                    )

                y_real = (
                    self.model.discriminator(
                        h_real_detached
                    )
                )

                # -----------------------------------------
                # FAKE LATENT
                # -----------------------------------------

                with torch.no_grad():

                    e_hat_detached = (
                        self.model.generator(
                            z
                        )
                    )

                    h_fake_detached = (
                        self.model.supervisor(
                            e_hat_detached
                        )
                    )

                y_fake_detached = (
                    self.model.discriminator(
                        h_fake_detached
                    )
                )

                # -----------------------------------------
                # DISCRIMINATOR LOSS
                # -----------------------------------------

                d_loss = discriminator_loss(
                    y_real,
                    y_fake_detached,
                    mask
                )

                # -----------------------------------------
                # BACKPROPAGATION
                # -----------------------------------------

                d_loss.backward()

                # -----------------------------------------
                # GRADIENT CLIPPING
                # -----------------------------------------

                torch.nn.utils.clip_grad_norm_(
                    self.model.discriminator.parameters(),
                    max_norm=1.0
                )

                # -----------------------------------------
                # UPDATE DISCRIMINATOR
                # -----------------------------------------

                self.optimizer_d.step()

                d_epoch_loss += (
                    d_loss.item()
                )

            # =================================================
            # EPOCH AVERAGE
            # =================================================

            g_epoch_loss /= len(
                self.dataloader
            )

            d_epoch_loss /= len(
                self.dataloader
            )

            print(
                f"Epoch [{epoch + 1}/{EPOCHS}] "
                f"| G Loss : {g_epoch_loss:.6f} "
                f"| D Loss : {d_epoch_loss:.6f}"
            )

        print(
            "\n✓ Phase 3 terminée."
        )


    # =====================================================
    # COMPLETE TRAINING
    # =====================================================

    def train(self):

        print("\n")
        print("=" * 70)
        print("              START TIMEGAN TRAINING")
        print("=" * 70)

        # =================================================
        # PHASE 1
        # =================================================

        self.train_embedder()

        # =================================================
        # PHASE 2
        # =================================================

        self.train_supervisor()

        # =================================================
        # PHASE 3
        # =================================================

        self.train_joint()

        # =================================================
        # SAVE
        # =================================================

        self.save_model()

        print("\n")
        print("=" * 70)
        print("             TIMEGAN TRAINING FINISHED")
        print("=" * 70)


    # =====================================================
    # SAVE MODEL
    # =====================================================

    def save_model(
        self,
        path="checkpoints/timegan.pt"
    ):

        directory = os.path.dirname(
            path
        )

        if directory:

            os.makedirs(
                directory,
                exist_ok=True
            )

        checkpoint = {

            # ---------------------------------------------
            # Dimensions
            # ---------------------------------------------

            "feature_dim":
                self.feature_dim,

            "sequence_length":
                self.sequence_length,

            # ---------------------------------------------
            # Models
            # ---------------------------------------------

            "embedder":
                self.model.embedder.state_dict(),

            "recovery":
                self.model.recovery.state_dict(),

            "generator":
                self.model.generator.state_dict(),

            "supervisor":
                self.model.supervisor.state_dict(),

            "discriminator":
                self.model.discriminator.state_dict(),

            # ---------------------------------------------
            # Training parameters
            # ---------------------------------------------

            "learning_rate":
                LEARNING_RATE,

            "epochs":
                EPOCHS
        }

        torch.save(
            checkpoint,
            path
        )

        print(
            f"\n✓ Model saved : {path}"
        )


    # =====================================================
    # LOAD MODEL
    # =====================================================

    def load_model(
        self,
        path="checkpoints/timegan.pt"
    ):

        if not os.path.exists(path):

            raise FileNotFoundError(
                f"\nModel introuvable : {path}"
            )

        checkpoint = torch.load(
            path,
            map_location=self.device
        )

        # =================================================
        # CHECK FEATURE DIMENSION
        # =================================================

        checkpoint_feature_dim = (
            checkpoint["feature_dim"]
        )

        if checkpoint_feature_dim != 68:

            raise ValueError(
                "\nLe modèle sauvegardé ne possède "
                "pas 68 features.\n"
                f"Feature dimension : "
                f"{checkpoint_feature_dim}"
            )

        # =================================================
        # CHECK SEQUENCE LENGTH
        # =================================================

        checkpoint_sequence_length = (
            checkpoint["sequence_length"]
        )

        if checkpoint_sequence_length != 5:

            raise ValueError(
                "\nLa longueur sauvegardée n'est "
                "pas égale à 5.\n"
                f"Sequence length : "
                f"{checkpoint_sequence_length}"
            )

        # =================================================
        # LOAD WEIGHTS
        # =================================================

        self.model.embedder.load_state_dict(
            checkpoint["embedder"]
        )

        self.model.recovery.load_state_dict(
            checkpoint["recovery"]
        )

        self.model.generator.load_state_dict(
            checkpoint["generator"]
        )

        self.model.supervisor.load_state_dict(
            checkpoint["supervisor"]
        )

        self.model.discriminator.load_state_dict(
            checkpoint["discriminator"]
        )

        print(
            f"\n✓ Model loaded : {path}"
        )

        print(
            "✓ Feature dimension :",
            checkpoint_feature_dim
        )

        print(
            "✓ Sequence length :",
            checkpoint_sequence_length
        )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    trainer = TimeGANTrainer()

    trainer.train()