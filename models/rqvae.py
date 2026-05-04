import torch
import torch.nn as nn
import torch.nn.functional as F

from .vqvae import Decoder, Encoder


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        num_quantizers: int = 4,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.num_quantizers = num_quantizers
        self.commitment_weight = commitment_weight
        self.use_ema = use_ema
        self.decay = decay
        self.epsilon = epsilon

        if not use_ema:
            self.embeddings = nn.ModuleList(
                [
                    nn.Embedding(num_embeddings, embedding_dim)
                    for _ in range(num_quantizers)
                ]
            )
            for emb in self.embeddings:
                emb.weight.data.uniform_(-1.0 / num_embeddings, 1.0 / num_embeddings)
        else:
            for d in range(num_quantizers):
                w = torch.empty(num_embeddings, embedding_dim).uniform_(
                    -1.0 / num_embeddings, 1.0 / num_embeddings
                )
                self.register_buffer(f"weight_{d}", w)
                self.register_buffer(
                    f"ema_cluster_size_{d}", torch.zeros(num_embeddings)
                )
                self.register_buffer(f"ema_w_{d}", w.clone())

    def _codebook(self, d: int) -> torch.Tensor:
        if not self.use_ema:
            return self.embeddings[d].weight
        return getattr(self, f"weight_{d}")

    def forward(self, x: torch.Tensor):
        x = x.permute(0, 2, 3, 1).contiguous()
        input_shape = x.shape
        flat_input = x.view(-1, self.embedding_dim)

        residual = flat_input
        total_quantized = torch.zeros_like(flat_input)
        commitment_loss = flat_input.new_zeros(())
        codebook_loss = flat_input.new_zeros(())

        for d in range(self.num_quantizers):
            codebook = self._codebook(d)

            distances = (
                torch.sum(residual**2, dim=1, keepdim=True)
                + torch.sum(codebook**2, dim=1)
                - 2 * torch.matmul(residual, codebook.t())
            )

            indices = torch.argmin(distances, dim=1).unsqueeze(1)
            encodings = torch.zeros(
                indices.shape[0], self.num_embeddings, device=x.device
            )
            encodings.scatter_(1, indices, 1)

            quantized = torch.matmul(encodings, codebook)

            if self.use_ema and self.training:
                ema_cluster_size = getattr(self, f"ema_cluster_size_{d}")
                ema_w = getattr(self, f"ema_w_{d}")

                ema_cluster_size.data.mul_(self.decay).add_(
                    encodings.sum(0), alpha=1 - self.decay
                )
                n = ema_cluster_size.sum()
                ema_cluster_size.data.copy_(
                    (ema_cluster_size + self.epsilon)
                    / (n + self.num_embeddings * self.epsilon)
                    * n
                )

                dw = torch.matmul(encodings.t(), residual)
                ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)

                getattr(self, f"weight_{d}").data.copy_(
                    ema_w / ema_cluster_size.unsqueeze(1)
                )

            commitment_loss = commitment_loss + F.mse_loss(quantized.detach(), residual)
            if not self.use_ema:
                codebook_loss = codebook_loss + F.mse_loss(quantized, residual.detach())

            residual = residual - quantized.detach()
            total_quantized = total_quantized + quantized

        if self.use_ema:
            rq_loss = self.commitment_weight * commitment_loss
        else:
            rq_loss = codebook_loss + self.commitment_weight * commitment_loss

        total_quantized = flat_input + (total_quantized - flat_input).detach()
        total_quantized = (
            total_quantized.view(input_shape).permute(0, 3, 1, 2).contiguous()
        )

        return total_quantized, rq_loss


class RQVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        embedding_dim: int = 16,
        num_embeddings: int = 512,
        num_quantizers: int = 4,
        commitment_weight: float = 0.25,
        use_ema: bool = True,
    ):
        super().__init__()
        self.encoder = Encoder(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            embedding_dim=embedding_dim,
        )
        self.quantizer = ResidualVectorQuantizer(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            num_quantizers=num_quantizers,
            commitment_weight=commitment_weight,
            use_ema=use_ema,
        )
        self.decoder = Decoder(
            embedding_dim=embedding_dim,
            hidden_channels=hidden_channels,
            out_channels=in_channels,
        )

    def forward(self, x: torch.Tensor):
        enc_out = self.encoder(x)
        quantized, rq_loss = self.quantizer(enc_out)
        dec_out = self.decoder(quantized)
        return dec_out, rq_loss
