# Vector Quantization on MNIST

Simple PyTorch implementations of AutoEncoder and VQ-VAE tested on the MNIST dataset.

## How to Run

Run the training script using `uv` (it will automatically handle environment setup and dependencies):

```bash
uv run python train.py --model autoencoder
uv run python train.py --model vqvae
```

## Results

Scripts will train for 3 epochs and automatically save the reconstructed test images to the `results/` folder.

### AutoEncoder
**Original / Reconstructed**
![AutoEncoder Original](results/autoencoder/original.png)
![AutoEncoder Reconstructed](results/autoencoder/reconstructed.png)

### VQ-VAE
**Original / Reconstructed**
![VQ-VAE Original](results/vqvae/original.png)
![VQ-VAE Reconstructed](results/vqvae/reconstructed.png)
