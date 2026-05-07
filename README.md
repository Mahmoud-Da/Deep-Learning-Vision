# 👁️ Automated Quality Control CNN

A professional Deep Learning Computer Vision pipeline using Python, PyTorch, Pipenv, and Docker.

## 🧠 Deep Learning Architecture

Unlike standard Machine Learning which relies on tabular data (CSVs), Deep Learning excels at unstructured data like images.
This project uses a **Convolutional Neural Network (CNN)**. It passes visual data through filters (`Conv2d` and `MaxPool2d`) to detect edges, shapes, and textures, learning to differentiate between perfect products and defective ones.

## 🚀 How to Run Locally (Using Pipenv)

1. **Install dependencies:** `pipenv install`
2. **Activate environment:** `pipenv shell`
3. **Train the CNN:** `python -m src.train` _(Generates images, trains network, saves `.pth`)_
4. **Predict an Image:** `python -m src.predict`

## 🐳 How to Run using Docker

1. **Build Image:**
   ```bash
   docker build -t vision-dl-project .
   ```
2. **Run Training:**
   _(Maps both your local `models/` and `data/` folder so you can actually look at the generated synthetic images!)_
   ```bash
   docker run --rm -v $(pwd)/models:/app/models -v $(pwd)/data:/app/data vision-dl-project
   ```
3. **Run Inference:**
   ```bash
   docker run --rm -v $(pwd)/models:/app/models -v $(pwd)/data:/app/data vision-dl-project python -m src.predict
   ```
