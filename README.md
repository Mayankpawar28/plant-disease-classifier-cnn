\# Plant Disease Classifier CNN

A Convolutional Neural Network (CNN) that detects diseases in plant leaves, trained on the **PlantVillage** dataset. Upload a leaf image and the model identifies whether the plant is healthy or diseased — useful for early detection in agriculture.

---

## Requirements

- Python 3.x
- TensorFlow / Keras
- NumPy
- Matplotlib
- Pillow (`PIL`)
- scikit-learn
- Kaggle API (`kaggle`)
- Google Colab

Install dependencies:

```bash
pip install tensorflow numpy matplotlib pillow scikit-learn kaggle
```

---

## Setup

### 1. Kaggle API Key
Upload your `kaggle.json` in Colab, then run:

```bash
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

### 2. Download Dataset

```bash
kaggle datasets download -d emmarex/plantdisease
unzip -o plantdisease.zip -d plant_disease
```

### 3. Train/Test Split
The notebook automatically splits the PlantVillage dataset into **80% training / 20% testing** using scikit-learn and copies images into the correct folder structure:

```
plantdisease/
├── train/
│   └── <class_name>/
└── test/
    └── <class_name>/
```

---

## Pipeline

### Step 1 — Preprocess Images
- Rescale pixel values to `[0, 1]`
- Apply augmentation on training data: zoom, horizontal flip, rotation
- Resize all images to **128×128 pixels**
- Batch size: **32**

### Step 2 — Build CNN Model

| Layer | Details |
|---|---|
| Conv2D + MaxPooling | 32 filters, 3×3, ReLU |
| Conv2D + MaxPooling | 64 filters, 3×3, ReLU |
| Conv2D + MaxPooling | 128 filters, 3×3, ReLU |
| Flatten | — |
| Dense | 128 units, ReLU |
| Dropout | 0.3 |
| Dense (output) | N classes, Softmax |

### Step 3 — Compile & Train
- **Loss:** Categorical cross-entropy
- **Optimizer:** Adam
- **Epochs:** 5

### Step 4 — Evaluate
Prints test accuracy after training.

### Step 5 — Predict on a Leaf Image
Loads a leaf image from the test set, preprocesses it, and outputs the predicted disease label.

### Step 6 — Visualize Training
Plots training vs. validation accuracy over epochs using Matplotlib.

---

## Example Output

```
Predicted Disease: Tomato_Early_blight
Path of the predicted image: plantdisease/test/Tomato_Early_blight/0a1a4b9d-b...jpg
Test Accuracy: 91.34%
```

---

## Dataset

**Source:** [PlantDisease on Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease) by emmarex

**Origin:** PlantVillage Dataset — 50,000+ leaf images across 38 disease classes covering crops like tomato, potato, corn, grape, and more.
