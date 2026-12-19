
import torch
import torch.nn as nn
import torch.nn.functional as F


class ZYPhorAI(nn.Module):
    def __init__(
        self,
        vocab_size=4096,
        embedding_dim=128,
        num_layers=4,
        num_heads=4,
        context_length=256,
        dropout=0.1
    ):
        super().__init__()

        self.context_length = context_length

        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=embedding_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers
        )

        self.norm = nn.LayerNorm(embedding_dim)

        self.output = nn.Linear(
            embedding_dim, vocab_size
        )

    def forward(self, tokens):
        batch_size, seq_length = tokens.shape

        if seq_length > self.context_length:
            raise ValueError("Contexto excede o limite do modelo.")

        positions = torch.arange(
            seq_length, device=tokens.device
        )

        x = (
            self.token_embedding(tokens)
            + self.position_embedding(positions)
        )

        causal_mask = torch.triu(
            torch.ones(
                seq_length,
                seq_length,
                device=tokens.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        x = self.transformer(
            x,
            mask=causal_mask
        )

        x = self.norm(x)

        return self.output(x)
