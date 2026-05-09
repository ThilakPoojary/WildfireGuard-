# 🔥 WildfireGuard

> AI-powered wildfire detection using a custom CNN — 97.87% accuracy, Streamlit web UI, supports single and batch image analysis.

---

## Demo

| Fire Detected | Area Clear |
|---|---|
| Model flags wildfire with confidence score | Model confirms no fire present |

---

## Overview

WildfireGuard is a deep learning project that classifies images as **fire** or **no fire** using a custom 3-layer Convolutional Neural Network built in PyTorch. It ships with a polished Streamlit web app for real-time inference.

---

## Features

- 🧠 Custom CNN trained from scratch with PyTorch
- 📊 97.87% test accuracy on held-out data
- 🖼️ Single image inference with confidence visualization
- 📂 Batch analysis — scan multiple images at once
- 💾 Best model auto-saved during training via checkpoint
- 🌐 Streamlit web UI — no code needed to run predictions

---

## Model Architecture

```
Input (3 × 254 × 254)
       ↓
Conv2d(3 → 32, 3×3)  → ReLU → MaxPool(2×2)
       ↓
Conv2d(32 → 64, 3×3) → ReLU → MaxPool(2×2)
       ↓
Conv2d(64 → 128, 3×3)→ ReLU → MaxPool(2×2)
       ↓
Flatten → Linear(131072 → 128) → ReLU
       ↓
Linear(128 → 2)   [Fire | No Fire]
```

| Parameter | Value |
|---|---|
| Input size | 254 × 254 RGB |
| Optimizer | Adam (default lr) |
| Loss | CrossEntropyLoss |
| Epochs | 10 |
| Batch size | 32 |
| Train images | 946 |
| Test accuracy | **97.87%** |
| Final val loss | 0.0143 |

---

## Project Structure

```
wildfireGuard/
├── wildfire_app.py      # Streamlit web app
├── wildfire.ipynb       # Training notebook
├── best_model.pth       # Saved model weights (after training)
├── training/            # Training images (fire / nofire folders)
│   ├── fire/
│   └── nofire/
└── testing/             # Test images
    ├── fire/
    └── nofire/
```

---

## Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/wildfireGuard.git
cd wildfireGuard
```

### 2. Install dependencies

```bash
pip install torch torchvision streamlit pillow
```

### 3. Train the model (optional — skip if you have `best_model.pth`)

Open and run `wildfire.ipynb` in Jupyter. The best model is automatically saved as `best_model.pth`.

### 4. Launch the web app

```bash
streamlit run wildfire_app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Dataset

The model was trained on a fire/no-fire image dataset organised into `training/` and `testing/` folders using the `ImageFolder` format expected by torchvision.

```
training/
├── fire/      ← wildfire images
└── nofire/    ← non-fire images
```

> You can use the [Fire Dataset on Kaggle](https://www.kaggle.com/datasets/phylake1337/fire-dataset) or any similar dataset in this structure.

---

## Requirements

```
torch
torchvision
streamlit
pillow
```

Or install all at once:

```bash
pip install torch torchvision streamlit pillow
```

---

## Results

```
Epoch  1/10  →  Train Loss: 0.5307  |  Val Loss: 0.1252
Epoch  2/10  →  Train Loss: 0.1147  |  Val Loss: 0.1375
Epoch  3/10  →  Train Loss: 0.0945  |  Val Loss: 0.0534
Epoch  4/10  →  Train Loss: 0.0614  |  Val Loss: 0.0521
Epoch  5/10  →  Train Loss: 0.0610  |  Val Loss: 0.0278
Epoch  6/10  →  Train Loss: 0.0350  |  Val Loss: 0.0176
Epoch  7/10  →  Train Loss: 0.1083  |  Val Loss: 0.0723
Epoch  8/10  →  Train Loss: 0.0601  |  Val Loss: 0.0337
Epoch  9/10  →  Train Loss: 0.0564  |  Val Loss: 0.0194
Epoch 10/10  →  Train Loss: 0.0310  |  Val Loss: 0.0143

Test Accuracy: 97.87%  (46 / 47 correct)
```

---

