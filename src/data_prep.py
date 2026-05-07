import os
import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.config import DATA_DIR, IMG_SIZE, BATCH_SIZE


def generate_synthetic_images():
    """Generates synthetic Normal and Defective images for Deep Learning."""
    classes = ['normal', 'defective']
    splits = {'train': 200, 'test': 50}  # Number of images per class

    if os.path.exists(os.path.join(DATA_DIR, 'train', 'normal')):
        print("Images already exist. Skipping generation.")
        return

    print("Generating synthetic images for Deep Learning...")
    for split, count in splits.items():
        for cls in classes:
            folder = os.path.join(DATA_DIR, split, cls)
            os.makedirs(folder, exist_ok=True)

            for i in range(count):
                # Create a blank gray image
                img = Image.new('L', (IMG_SIZE, IMG_SIZE), color=200)
                draw = ImageDraw.Draw(img)

                # Draw a "product" (a central dark circle)
                margin = 16
                draw.ellipse([margin, margin, IMG_SIZE-margin,
                             IMG_SIZE-margin], fill=100)

                # If defective, add random white/black noise "scratches"
                if cls == 'defective':
                    pixels = np.array(img)
                    noise = np.random.randint(0, 2, (IMG_SIZE, IMG_SIZE)) * 255
                    mask = np.random.rand(
                        IMG_SIZE, IMG_SIZE) > 0.95  # 5% noise
                    pixels[mask] = noise[mask]
                    img = Image.fromarray(pixels.astype('uint8'))

                img.save(os.path.join(folder, f"{cls}_{i}.png"))


def get_dataloaders():
    generate_synthetic_images()

    # Deep Learning standard: Transform images to PyTorch Tensors and Normalize
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),  # Converts 0-255 pixels to 0.0-1.0 floats
        transforms.Normalize(mean=[0.5], std=[0.5])  # Centers data around 0
    ])

    # Use torchvision's built-in ImageFolder (loads images based on folder names)
    train_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'train'), transform=transform)
    test_dataset = datasets.ImageFolder(
        os.path.join(DATA_DIR, 'test'), transform=transform)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # The classes map to indices: {'defective': 0, 'normal': 1}
    return train_loader, test_loader, train_dataset.classes
