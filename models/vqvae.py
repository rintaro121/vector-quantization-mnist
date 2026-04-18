import torch
import torch.nn as nn


import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        commitment_weight=0.25,
        use_ema=True,
        decay=0.99,
        epsilon=1e-5,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_embeddings = num_embeddings
        self.commitment_weight = commitment_weight
        self.use_ema = use_ema
        self.decay = decay
        self.epsilon = epsilon

        if not self.use_ema:
            self.embedding = nn.Embedding(num_embeddings, embedding_dim)
            self.embedding.weight.data.uniform_(
                -1.0 / num_embeddings, 1.0 / num_embeddings
            )
        else:
            self.register_buffer("weight", torch.Tensor(num_embeddings, embedding_dim))
            self.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)

            self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
            self.register_buffer("ema_w", self.weight.data.clone())

    def forward(self, x):
        # (B, C, H, W) -> (B, H, W, C)
        x = x.permute(0, 2, 3, 1).contiguous()
        flat_input = x.view(-1, self.embedding_dim)

        if not self.use_ema:
            distances = (
                torch.sum(flat_input**2, dim=1, keepdim=True)
                + torch.sum(self.embedding.weight**2, dim=1)
                - 2 * torch.matmul(flat_input, self.embedding.weight.t())
            )

            encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
            encodings = torch.zeros(
                encoding_indices.shape[0], self.num_embeddings, device=x.device
            )
            encodings.scatter_(1, encoding_indices, 1)

            quantized = torch.matmul(encodings, self.embedding.weight).view(x.shape)

            e_latent_loss = F.mse_loss(quantized.detach(), x)
            q_latent_loss = F.mse_loss(quantized, x.detach())
            vq_loss = q_latent_loss + self.commitment_weight * e_latent_loss
        else:
            distances = (
                torch.sum(flat_input**2, dim=1, keepdim=True)
                + torch.sum(self.weight**2, dim=1)
                - 2 * torch.matmul(flat_input, self.weight.t())
            )

            encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
            encodings = torch.zeros(
                encoding_indices.shape[0], self.num_embeddings, device=x.device
            )
            encodings.scatter_(1, encoding_indices, 1)

            if self.training:
                # Update EMA cluster size
                self.ema_cluster_size.data.mul_(self.decay).add_(
                    encodings.sum(0), alpha=1 - self.decay
                )

                # Laplace smoothing
                n = self.ema_cluster_size.sum()
                self.ema_cluster_size.data.copy_(
                    (self.ema_cluster_size + self.epsilon)
                    / (n + self.num_embeddings * self.epsilon)
                    * n
                )

                # Update EMA weight
                dw = torch.matmul(encodings.t(), flat_input)
                self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)

                # Normalize weight
                self.weight.data.copy_(self.ema_w / self.ema_cluster_size.unsqueeze(1))

            quantized = torch.matmul(encodings, self.weight).view(x.shape)
            e_latent_loss = F.mse_loss(quantized.detach(), x)
            vq_loss = self.commitment_weight * e_latent_loss

        # Straight Through Estimator
        quantized = x + (quantized - x).detach()

        # (B, H, W, C) -> (B, C, H, W)
        quantized = quantized.permute(0, 3, 1, 2).contiguous()

        return quantized, vq_loss


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        embedding_dim: int = 16,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                hidden_channels,
                embedding_dim,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(
        self,
        embedding_dim: int = 16,
        hidden_channels: int = 64,
        out_channels: int = 1,
    ):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                embedding_dim,
                hidden_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                hidden_channels,
                out_channels,
                kernel_size=4,
                stride=2,
                padding=1,
            ),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class VQVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        embedding_dim: int = 16,
        num_embeddings: int = 512,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
    ):
        super().__init__()
        self.quantizer = VectorQuantizer(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            commitment_weight=commitment_weight,
            use_ema=use_ema,
        )
        self.encoder = Encoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
        )
        self.decoder = Decoder(
            embedding_dim=embedding_dim,
            hidden_channels=hidden_channels,
            out_channels=in_channels,
        )

    def forward(self, x: torch.Tensor):
        enc_out = self.encoder(x)
        quantized, vq_loss = self.quantizer(enc_out)
        dec_out = self.decoder(quantized)
        return dec_out, vq_loss
