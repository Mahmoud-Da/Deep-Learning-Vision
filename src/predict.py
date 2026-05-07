import torch
from torchvision import transforms
from PIL import Image
import os
from src.model import DefectDetectionCNN
from src.config import MODEL_PATH, DATA_DIR


def predict_image(image_path):
    print(f"Analyzing image: {image_path}")

    # 1. Define the exact same transform used in training
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 2. Load and transform image
    try:
        img = Image.open(image_path)
        # Add batch dimension [1, 1, 64, 64]
        img_tensor = transform(img).unsqueeze(0)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 3. Load CNN Model
    model = DefectDetectionCNN()
    try:
        model.load_state_dict(torch.load(MODEL_PATH))
        model.eval()
    except FileNotFoundError:
        print("Error: Model not found. Train it first!")
        return

    # 4. Predict
    classes = ['defective', 'normal']
    with torch.no_grad():
        outputs = model(img_tensor)
        # Apply Softmax to convert raw scores into percentages
        probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
        predicted_idx = torch.argmax(probabilities).item()

    print("\n--- AI Vision Report ---")
    print(f"Prediction: {classes[predicted_idx].upper()}")
    print(f"Confidence: {probabilities[predicted_idx].item():.2%}")


if __name__ == "__main__":
    # Test it on one of the generated test images
    test_img = os.path.join(DATA_DIR, 'test', 'defective', 'defective_0.png')
    predict_image(test_img)
