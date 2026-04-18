from .autoencoder import AutoEncoder
from .rqvae import RQVAE
from .vqvae import VQVAE


def create_model(model_name: str, **kwargs):
    if model_name == "autoencoder":
        return AutoEncoder(**kwargs)
    elif model_name == "rqvae":
        return RQVAE(**kwargs)
    elif model_name == "vqvae":
        return VQVAE(**kwargs)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
