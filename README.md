# Oxford 102 Flower Image Classification

> **CDS6354 Machine Learning Course Project**  
> Group 6 | Class Section: TC1L/T

---

## 📌 Project Overview

This project focuses on fine-grained image classification on the **Oxford 102 Category Flower Dataset**. The objective is to evaluate and compare traditional machine learning approaches against deep learning architectures, ranging from linear baselines to deep convolutional neural networks with transfer learning.

### 🎯 Key Objectives
- Perform **Exploratory Data Analysis (EDA)** and preprocessing on 102 classes of flower images.
- Develop baseline models using **Logistic Regression** combined with **Principal Component Analysis (PCA)**.
- Implement an **Artificial Neural Network (ANN)** as an intermediate non-linear model.
- Apply **Transfer Learning with VGG16** (pre-trained on ImageNet) to achieve high classification accuracy.
- Evaluate model generalizability, analyze overfitting/underfitting, and generate test set predictions.

---

## 📊 Dataset Description

The dataset used is the [Oxford 102 Category Flower Dataset](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), consisting of 102 flower categories commonly found in the United Kingdom.
- **Classes**: 102 categories
- **Scale**: Between 40 and 258 images per class
- **Challenges**: Large pose, lighting, and scale variations; high intra-class variance and subtle inter-class differences.

> ⚠️ **Note**: Due to GitHub file size limitations, raw datasets (`dataset/`) and preprocessed array dumps (`*.npy`) are excluded from this repository via `.gitignore`. You can obtain the raw images from [Oxford VGG Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) or Kaggle.

---

## 🏗️ Project Structure

```bash
├── Code.ipynb                # Main Jupyter Notebook (EDA, Preprocessing, Models & Evaluation)
├── vgg16_training.ipynb      # Dedicated training notebook for VGG16 transfer learning
├── prediction_code.py        # Standalone inference script for test set predictions
├── sample_submission.csv     # Sample format for submission
├── Requirement.txt           # Project dependencies & libraries
├── .gitignore                # Excludes large .npy arrays, checkpoints & datasets
└── README.md                 # Project documentation
```

---

## 🔬 Models & Methodology

| Model | Technique | Role |
| :--- | :--- | :--- |
| **Logistic Regression** | Flattened vectors + PCA Dimensionality Reduction + L2 Regularization | Baseline linear benchmark |
| **ANN (Multi-Layer Perceptron)** | Multi-layer architecture with Dropout & Batch Normalization | Non-linear feature representation |
| **VGG16 (CNN)** | Pre-trained ImageNet weights + Fine-tuning + Data Augmentation | State-of-the-art Deep Learning |

### Preprocessing & Data Augmentation
- **Image Resizing & Normalization**: Z-score normalization matching ImageNet distributions.
- **Augmentation (for CNN)**: Random horizontal flips, rotations, and color jitter to improve robustness and reduce overfitting.
- **PCA (for Classical Models)**: Dimensionality reduction applied to flattened pixel representations to remove redundancy and accelerate convergence.

---

## 🚀 Getting Started

### 1. Prerequisites & Environment Setup
Clone this repository and set up a Python 3.8+ environment:

```bash
git clone https://github.com/Weiwei-cpu/<YOUR-REPO-NAME>.git
cd <YOUR-REPO-NAME>
```

Install the required dependencies:
```bash
pip install torch torchvision torchaudio scikit-learn pandas numpy matplotlib opencv-python pillow
```

### 2. Running the Experiments
- Open and execute **`Code.ipynb`** in Jupyter Notebook or VS Code to reproduce the full pipeline (EDA, Logistic Regression, ANN, and VGG16 evaluation).
- Run **`vgg16_training.ipynb`** for standalone CNN experiments.

### 3. Generating Predictions
To generate test set predictions and output `submission.csv`:
```bash
python prediction_code.py
```

---

## 👥 Contributors

**Group 6 (CDS6354 Machine Learning)**

| Student Name | Student ID |
| :--- | :--- |
| **Lee Wei Jin** | 1231303466 |
| **Wong Yi Shan** | 1221102684 |
| **Eric Man Lik Hong** | 1231301176 |
| **Siow Zhi Jin** | 1221102059 |

---

## 📚 References
- Nilsback, M-E. and Zisserman, A. *Automated flower classification over a large number of classes*. Proceedings of the Indian Conference on Computer Vision, Graphics and Image Processing (2008).
- Simonyan, K., & Zisserman, A. *Very Deep Convolutional Networks for Large-Scale Image Recognition*. arXiv preprint arXiv:1409.1556 (2014).
- 
