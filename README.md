# Vector Quantization on MNIST

Simple PyTorch implementations of AutoEncoder, VQ-VAE and RQ-VAE tested on the MNIST dataset.

![RQ-VAE Overview](imgs/rqvae.png)  

## How to Run

Run the training script using `uv` (it will automatically handle environment setup and dependencies):

```bash
uv run python train.py --model autoencoder
uv run python train.py --model vqvae
uv run python train.py --model rqvae
```

## Results

Scripts will train for 3 epochs and automatically save the reconstructed test images to the `results/` folder.

### AutoEncoder
Original Image  
![AutoEncoder Original](results/autoencoder/original.png)  
Reconstructed Image  
![AutoEncoder Reconstructed](results/autoencoder/reconstructed.png)  


### VQ-VAE
Original Image  
![VQ-VAE Original](results/vqvae/original.png)  
Reconstructed Image  
![VQ-VAE Reconstructed](results/vqvae/reconstructed.png)

### RQ-VAE
Original Image  
![RQ-VAE Original](results/rqvae/original.png)  
Reconstructed Image  
![RQ-VAE Reconstructed](results/rqvae/reconstructed.png)