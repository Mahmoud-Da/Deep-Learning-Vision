import torch.nn as nn


class DefectDetectionCNN(nn.Module):
    """
    A Convolutional Neural Network (CNN). 
    Unlike MLPs, CNNs use 'filters' to scan images for shapes, edges, and textures.
    """

    def __init__(self):
        super(DefectDetectionCNN, self).__init__()

        # Block 1: Scan for basic features (edges/lines)
        # Input: 1 channel (Grayscale), Output: 16 channels, Filter size: 3x3
        self.conv1 = nn.Conv2d(
            in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        # Shrinks image by half (64x64 -> 32x32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: Scan for complex features (shapes/defects)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        # Shrinks image by half again (32x32 -> 16x16)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully Connected Block: Make the final decision
        self.flatten = nn.Flatten()
        # Math: 32 channels * 16 height * 16 width = 8192 parameters
        self.fc1 = nn.Linear(32 * 16 * 16, 128)
        self.relu3 = nn.ReLU()
        # Output: 2 classes (Defective, Normal)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        # Pass through Conv Block 1
        x = self.pool1(self.relu1(self.conv1(x)))
        # Pass through Conv Block 2
        x = self.pool2(self.relu2(self.conv2(x)))
        # Flatten and Classify
        x = self.flatten(x)
        x = self.relu3(self.fc1(x))
        x = self.fc2(x)
        return x  # Returns raw scores (logits) for the 2 classes
