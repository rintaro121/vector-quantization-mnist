import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torchvision.utils import save_image

from models import create_model

NUM_EPOCHS = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="autoencoder", choices=["vqvae", "rqvae", "autoencoder"]
    )
    args = parser.parse_args()
    model_name = args.model

    model = create_model(model_name)

    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
    )

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    for epoch in range(NUM_EPOCHS):
        total_loss = 0.0
        for batch_idx, (img, _) in enumerate(train_loader):
            if args.model in ("vqvae", "rqvae"):
                output, vq_loss = model(img)
                recon_loss = criterion(output, img)
                loss = recon_loss + vq_loss
            else:
                output = model(img)
                loss = criterion(output, img)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch}: Loss {total_loss / len(train_loader)}")

    model.eval()
    with torch.no_grad():
        # Get a single batch from the test loader
        img, _ = next(iter(test_loader))

        # Forward pass through the model
        if args.model in ("vqvae", "rqvae"):
            output, _ = model(img)
        else:
            output = model(img)

        # Reshape back to image dimensions
        original_img = img.view(-1, 1, 28, 28)
        output_img = output.view(-1, 1, 28, 28)

        # Save the original and reconstructed images as tiled grids (32 images each)
        os.makedirs(f"results/{args.model}", exist_ok=True)
        save_image(original_img, f"results/{args.model}/original.png")
        save_image(output_img, f"results/{args.model}/reconstructed.png")

        print(f"Saved images into results/{args.model}/ directory.")


if __name__ == "__main__":
    main()
