import torch
import torch.nn as nn


class GRUMultiTask(nn.Module):
    """
    Backbone GRU partagé + deux têtes de sortie :
      - event_head  : classification du prochain événement clinique
      - time_head   : régression du délai (en heures, après standardisation)
                       avant cet événement

    Le padding étant à GAUCHE et l'historique garanti non-vide
    (target_index >= 1), le dernier pas de temps de la séquence est
    TOUJOURS un vrai événement -- on peut donc utiliser directement la
    sortie du GRU au dernier timestep comme représentation, sans
    pack_padded_sequence.
    """

    def __init__(self, input_dim, hidden_dim, num_layers, num_event_classes, dropout=0.2):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)

        self.event_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_event_classes),
        )

        self.time_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # x : (batch, T, F)
        out, _ = self.gru(x)          # out : (batch, T, hidden_dim)
        last = out[:, -1, :]          # dernier pas de temps -- toujours réel
        last = self.dropout(last)

        event_logits = self.event_head(last)   # (batch, num_event_classes)
        time_pred = self.time_head(last).squeeze(-1)  # (batch,)

        return event_logits, time_pred