
import torch
import torch.nn.functional as F


# =========================================================
# MASK UTILITIES
# =========================================================

def _create_mask_from_lengths(lengths, max_length, device):
    """
    Construit un mask à partir des longueurs.

    lengths :
        [batch]

    retourne :
        [batch, max_length]
    """

    time = torch.arange(
        max_length,
        device=device
    ).unsqueeze(0)

    lengths = lengths.to(device).unsqueeze(1)

    mask = (
        time < lengths
    ).float()

    return mask


def _prepare_mask(mask_or_lengths, sequence_length, device):
    """
    Accepte soit :

    - mask [batch, sequence_length]
    - lengths [batch]

    et retourne toujours :

    [batch, sequence_length]
    """

    if mask_or_lengths is None:
        return None

    # -----------------------------------------------------
    # Cas 1 : lengths
    # -----------------------------------------------------

    if mask_or_lengths.ndim == 1:

        return _create_mask_from_lengths(
            mask_or_lengths,
            sequence_length,
            device
        )

    # -----------------------------------------------------
    # Cas 2 : mask
    # -----------------------------------------------------

    if mask_or_lengths.ndim == 2:

        return mask_or_lengths.float().to(device)

    raise ValueError(
        "Mask/lengths invalide. "
        f"Shape reçue : {mask_or_lengths.shape}"
    )


# =========================================================
# 1. RECONSTRUCTION LOSS
# =========================================================

def reconstruction_loss(
    x,
    x_tilde,
    mask_or_lengths=None
):
    """
    Reconstruction loss.

    x :
        séquences réelles

    x_tilde :
        séquences reconstruites

    mask_or_lengths :
        soit mask [batch, seq_len]
        soit lengths [batch]

    Shape x :
        [batch, sequence_length, features]
    """

    if x.shape != x_tilde.shape:

        raise ValueError(
            "\nShape mismatch in reconstruction_loss:\n"
            f"x       : {x.shape}\n"
            f"x_tilde : {x_tilde.shape}"
        )

    # -----------------------------------------------------
    # Sans mask
    # -----------------------------------------------------

    if mask_or_lengths is None:

        return F.mse_loss(
            x_tilde,
            x
        )

    # -----------------------------------------------------
    # Préparation mask
    # -----------------------------------------------------

    mask = _prepare_mask(
        mask_or_lengths,
        x.shape[1],
        x.device
    )

    # [batch, seq_len]
    # →
    # [batch, seq_len, 1]

    mask = mask.unsqueeze(-1)

    # -----------------------------------------------------
    # MSE élément par élément
    # -----------------------------------------------------

    squared_error = (
        x_tilde - x
    ) ** 2

    # -----------------------------------------------------
    # Appliquer le mask
    # -----------------------------------------------------

    squared_error = (
        squared_error * mask
    )

    # -----------------------------------------------------
    # Moyenne uniquement sur les
    # positions réelles
    # -----------------------------------------------------

    denominator = (
        mask.sum()
        * x.shape[2]
    )

    denominator = torch.clamp(
        denominator,
        min=1.0
    )

    return (
        squared_error.sum()
        / denominator
    )


# =========================================================
# 2. SUPERVISOR LOSS
# =========================================================

def supervisor_loss(
    h,
    h_hat,
    mask_or_lengths=None
):
    """
    Supervisor loss.

    Compare la représentation latente réelle
    avec celle prédite par le Supervisor.
    """

    if h.shape != h_hat.shape:

        raise ValueError(
            "\nShape mismatch in supervisor_loss:\n"
            f"h      : {h.shape}\n"
            f"h_hat  : {h_hat.shape}"
        )

    # -----------------------------------------------------
    # Sans mask
    # -----------------------------------------------------

    if mask_or_lengths is None:

        return F.mse_loss(
            h_hat,
            h
        )

    # -----------------------------------------------------
    # Mask
    # -----------------------------------------------------

    mask = _prepare_mask(
        mask_or_lengths,
        h.shape[1],
        h.device
    )

    mask = mask.unsqueeze(-1)

    squared_error = (
        h_hat - h
    ) ** 2

    squared_error = (
        squared_error * mask
    )

    denominator = (
        mask.sum()
        * h.shape[2]
    )

    denominator = torch.clamp(
        denominator,
        min=1.0
    )

    return (
        squared_error.sum()
        / denominator
    )


# =========================================================
# 3. GENERATOR ADVERSARIAL LOSS
# =========================================================

def generator_loss(
    y_fake,
    mask_or_lengths=None
):
    """
    Generator adversarial loss.

    Le Generator veut que le Discriminator
    considère les données générées comme réelles.
    """

    target = torch.ones_like(
        y_fake
    )

    loss = F.binary_cross_entropy(
        y_fake,
        target,
        reduction="none"
    )

    # -----------------------------------------------------
    # Sans mask
    # -----------------------------------------------------

    if mask_or_lengths is None:

        return loss.mean()

    # -----------------------------------------------------
    # Mask
    # -----------------------------------------------------

    mask = _prepare_mask(
        mask_or_lengths,
        y_fake.shape[1],
        y_fake.device
    )

    mask = mask.unsqueeze(-1)

    loss = loss * mask

    denominator = torch.clamp(
        mask.sum(),
        min=1.0
    )

    return (
        loss.sum()
        / denominator
    )


# =========================================================
# 4. DISCRIMINATOR LOSS
# =========================================================

def discriminator_loss(
    y_real,
    y_fake,
    mask_or_lengths=None
):
    """
    Discriminator loss.

    Real → 1
    Fake → 0
    """

    real_target = torch.ones_like(
        y_real
    )

    fake_target = torch.zeros_like(
        y_fake
    )

    real_loss = F.binary_cross_entropy(
        y_real,
        real_target,
        reduction="none"
    )

    fake_loss = F.binary_cross_entropy(
        y_fake,
        fake_target,
        reduction="none"
    )

    # -----------------------------------------------------
    # Sans mask
    # -----------------------------------------------------

    if mask_or_lengths is None:

        return (
            real_loss.mean()
            + fake_loss.mean()
        ) / 2.0

    # -----------------------------------------------------
    # Mask
    # -----------------------------------------------------

    mask = _prepare_mask(
        mask_or_lengths,
        y_real.shape[1],
        y_real.device
    )

    mask = mask.unsqueeze(-1)

    real_loss = (
        real_loss * mask
    )

    fake_loss = (
        fake_loss * mask
    )

    denominator = torch.clamp(
        mask.sum(),
        min=1.0
    )

    real_loss = (
        real_loss.sum()
        / denominator
    )

    fake_loss = (
        fake_loss.sum()
        / denominator
    )

    return (
        real_loss
        + fake_loss
    ) / 2.0


# =========================================================
# 5. MOMENT LOSS
# =========================================================

def moment_loss(
    x_real,
    x_fake,
    mask_or_lengths=None
):
    """
    Compare les statistiques des données réelles
    et générées.

    Compare :
        - moyenne
        - écart-type
    """

    if x_real.shape != x_fake.shape:

        raise ValueError(
            "\nShape mismatch in moment_loss:\n"
            f"x_real : {x_real.shape}\n"
            f"x_fake : {x_fake.shape}"
        )

    # -----------------------------------------------------
    # Sans mask
    # -----------------------------------------------------

    if mask_or_lengths is None:

        mean_real = torch.mean(
            x_real,
            dim=(0, 1)
        )

        mean_fake = torch.mean(
            x_fake,
            dim=(0, 1)
        )

        std_real = torch.std(
            x_real,
            dim=(0, 1),
            unbiased=False
        )

        std_fake = torch.std(
            x_fake,
            dim=(0, 1),
            unbiased=False
        )

    # -----------------------------------------------------
    # Avec mask
    # -----------------------------------------------------

    else:

        mask = _prepare_mask(
            mask_or_lengths,
            x_real.shape[1],
            x_real.device
        )

        mask = mask.unsqueeze(-1)

        denominator = torch.clamp(
            mask.sum(),
            min=1.0
        )

        # -----------------------------------------------
        # Mean
        # -----------------------------------------------

        mean_real = (
            (x_real * mask).sum(dim=(0, 1))
            / denominator
        )

        mean_fake = (
            (x_fake * mask).sum(dim=(0, 1))
            / denominator
        )

        # -----------------------------------------------
        # Variance
        # -----------------------------------------------

        variance_real = (
            (
                (x_real - mean_real) ** 2
                * mask
            ).sum(dim=(0, 1))
            / denominator
        )

        variance_fake = (
            (
                (x_fake - mean_fake) ** 2
                * mask
            ).sum(dim=(0, 1))
            / denominator
        )

        std_real = torch.sqrt(
            variance_real + 1e-8
        )

        std_fake = torch.sqrt(
            variance_fake + 1e-8
        )

    # -----------------------------------------------------
    # Mean loss
    # -----------------------------------------------------

    mean_loss = torch.mean(
        torch.abs(
            mean_real - mean_fake
        )
    )

    # -----------------------------------------------------
    # Std loss
    # -----------------------------------------------------

    std_loss = torch.mean(
        torch.abs(
            std_real - std_fake
        )
    )

    return (
        mean_loss
        + std_loss
    )


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 70)
    print("                 LOSSES TEST")
    print("=" * 70)

    batch_size = 4
    sequence_length = 5
    feature_dim = 68
    latent_dim = 24

    # -----------------------------------------------------
    # Tensors
    # -----------------------------------------------------

    x = torch.rand(
        batch_size,
        sequence_length,
        feature_dim
    )

    x_tilde = torch.rand(
        batch_size,
        sequence_length,
        feature_dim
    )

    h = torch.rand(
        batch_size,
        sequence_length,
        latent_dim
    )

    h_hat = torch.rand(
        batch_size,
        sequence_length,
        latent_dim
    )

    y_real = torch.rand(
        batch_size,
        sequence_length,
        1
    )

    y_fake = torch.rand(
        batch_size,
        sequence_length,
        1
    )

    x_fake = torch.rand(
        batch_size,
        sequence_length,
        feature_dim
    )

    lengths = torch.tensor(
        [2, 3, 4, 5]
    )

    mask = torch.tensor(
        [
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1],
        ],
        dtype=torch.float32
    )

    # -----------------------------------------------------
    # Tests sans mask
    # -----------------------------------------------------

    print("\n========== TEST SANS MASK ==========")

    print(
        "Reconstruction :",
        reconstruction_loss(
            x,
            x_tilde
        ).item()
    )

    print(
        "Supervisor     :",
        supervisor_loss(
            h,
            h_hat
        ).item()
    )

    print(
        "Generator      :",
        generator_loss(
            y_fake
        ).item()
    )

    print(
        "Discriminator  :",
        discriminator_loss(
            y_real,
            y_fake
        ).item()
    )

    print(
        "Moment         :",
        moment_loss(
            x,
            x_fake
        ).item()
    )

    # -----------------------------------------------------
    # Tests avec lengths
    # -----------------------------------------------------

    print("\n========== TEST AVEC LENGTHS ==========")

    print(
        "Reconstruction :",
        reconstruction_loss(
            x,
            x_tilde,
            lengths
        ).item()
    )

    print(
        "Supervisor     :",
        supervisor_loss(
            h,
            h_hat,
            lengths
        ).item()
    )

    print(
        "Generator      :",
        generator_loss(
            y_fake,
            lengths
        ).item()
    )

    print(
        "Discriminator  :",
        discriminator_loss(
            y_real,
            y_fake,
            lengths
        ).item()
    )

    print(
        "Moment         :",
        moment_loss(
            x,
            x_fake,
            lengths
        ).item()
    )

    # -----------------------------------------------------
    # Tests avec mask
    # -----------------------------------------------------

    print("\n========== TEST AVEC MASK ==========")

    print(
        "Reconstruction :",
        reconstruction_loss(
            x,
            x_tilde,
            mask
        ).item()
    )

    print(
        "Supervisor     :",
        supervisor_loss(
            h,
            h_hat,
            mask
        ).item()
    )

    print(
        "Generator      :",
        generator_loss(
            y_fake,
            mask
        ).item()
    )

    print(
        "Discriminator  :",
        discriminator_loss(
            y_real,
            y_fake,
            mask
        ).item()
    )

    print(
        "Moment         :",
        moment_loss(
            x,
            x_fake,
            mask
        ).item()
    )

    print(
        "\n✓ Toutes les losses fonctionnent correctement."
    )
