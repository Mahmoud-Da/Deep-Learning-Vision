import torch
import torch.nn as nn
import torch.optim as optim
import os
from src.model import DefectDetectionCNN
from src.data_prep import get_dataloaders
from src.config import LEARNING_RATE, EPOCHS, MODEL_PATH


def train_dl_model():
    print("--- Starting Deep Learning Vision Pipeline ---")

    # 1. Prepare Data
    train_loader, test_loader, classes = get_dataloaders()
    print(f"Classes detected: {classes}")

    # 2. Setup Device (Use GPU if available, else CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # 3. Initialize Model, Loss, and Optimizer
    model = DefectDetectionCNN().to(device)
    # CrossEntropyLoss is standard for Multi-class/Binary classification in CNNs
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass (Backpropagation)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Track metrics
            running_loss += loss.item()
            # Get highest score class
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_acc = 100 * correct / total
        print(
            f"Epoch [{epoch+1}/{EPOCHS}] | Loss: {running_loss/len(train_loader):.4f} | Train Accuracy: {epoch_acc:.2f}%")

    # Save Model
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nDeep Learning Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train_dl_model()
