# Applied Machine Learning

Four machine learning projects that progress from algorithms implemented by hand in NumPy to deep learning in PyTorch and real-time object detection with YOLOv5. Built for the Applied Machine Learning course at FAST-NUCES Islamabad (2025).

| # | Project | Task | Techniques | Best result |
|---|---|---|---|---|
| 1 | [Linear Regression with Gradient Descent](01-linear-regression-gradient-descent) | Regression | Batch GD, SGD, Mini-Batch SGD, written in NumPy | Mini-batch SGD matched batch GD's loss (~0.50) with faster updates |
| 2 | [Logistic Regression & SVM](02-logistic-regression-svm) | Binary classification | Logistic Regression and SVM written in NumPy, imputation and scaling comparison | SVM F1 = 0.51 |
| 3 | [Rock-Paper-Scissors with PyTorch](03-rock-paper-scissors-pytorch) | Image classification | ANN, CNN, ResNet, TensorBoard | ResNet: **98.7 % accuracy** |
| 4 | [Stationery Detection & Billing](04-stationery-detection-yolov5) | Object detection + web app | YOLOv5, Roboflow, Streamlit | **mAP@0.5 = 0.986** |

---

## 1. Linear Regression with Gradient Descent

Predicts **economic loss from traffic accidents** (132,000 records, 30 attributes) without using scikit-learn.

- Data cleaning, missing-value imputation, one-hot encoding and standardisation
- Exploratory data analysis and feature selection
- Implemented from scratch: **Batch Gradient Descent, Stochastic Gradient Descent and Mini-Batch SGD** (batch sizes 16 and 32)
- **Finding:** batch GD and mini-batch SGD reached the lowest loss (~0.500). Plain SGD converged faster per update but was noisier and settled at a higher loss (~0.508). Mini-batch SGD gives the best balance of speed and stability.

## 2. Logistic Regression & SVM for Income Classification

Predicts whether a person earns more than $50K, using the **UCI Adult Census Income** dataset.

- EDA: distributions, outlier detection, correlation matrix, income by age
- Compared **linear-regression imputation vs. mean imputation** and **log scaling vs. robust (median/IQR) scaling**
- Implemented from scratch: **Logistic Regression** (sigmoid, binary cross-entropy), a **linear SVM** (hinge loss, L2 regularisation), and all evaluation metrics

| Preprocessing | LR F1 | SVM F1 |
|---|---|---|
| Linear-regression imputation + log scaling | 0.01 | 0.13 |
| Linear-regression imputation + robust scaling | 0.42 | 0.45 |
| Mean imputation + log scaling | 0.01 | 0.06 |
| Mean imputation + robust scaling | 0.33 | **0.51** |

**Finding:** accuracy stayed at 72–76 % in every setup, but F1 score varied a lot. Because the classes are imbalanced, accuracy alone is misleading. Robust scaling greatly improved recall.

## 3. Rock-Paper-Scissors Classification with PyTorch

Classifies hand-gesture images (2,520 training and 372 validation images, 3 classes) with three neural network architectures of increasing depth.

- Custom normalisation using the dataset's own mean and standard deviation
- Data augmentation: random flips and rotations
- Models: a fully connected **ANN**, a 3-block **CNN** with batch normalisation and global average pooling, and a **ResNet** with residual blocks built from scratch
- Training with dropout, L2 weight decay, learning-rate scheduling, early stopping and checkpointing
- **TensorBoard** logging of loss, accuracy, confusion matrices and sample predictions
- Feature-map visualisation with forward hooks

| Model | Test accuracy | F1 score |
|---|---|---|
| ANN | 69.4 % | 0.69 |
| CNN | 77.4 % | 0.77 |
| **ResNet** | **98.7 %** | **0.99** |

**Finding:** the ANN flattens images and loses spatial information. The CNN improves on it but overfits (95 % training vs ~77 % validation accuracy). Residual connections allowed a much deeper network to train well and generalise. The full analysis is in [report.pdf](03-rock-paper-scissors-pytorch/report.pdf).

## 4. Stationery Item Detection & Bill Calculator

An end-to-end computer vision system that detects stationery items in a photo and generates an itemised bill.

- **Data:** collected and annotated 150 images in **Roboflow** with 4 classes (pencil, eraser, sharpener, scale/ruler), expanded to 315 training images with augmentation
- **Model:** fine-tuned **YOLOv5s** at 640×640 resolution
- **App:** a **Streamlit** web app where you upload a photo and get bounding boxes, item counts and the total bill

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|
| 0.997 | 0.979 | **0.986** | 0.656 |

*(Best epoch, measured on 30 validation images with 121 objects.)*

**Run the app:**
```bash
cd 04-stationery-detection-yolov5
pip install streamlit torch pandas pillow numpy
# place your trained weights in this folder as best.pt
streamlit run app.py
```

---

## Tech stack

Python · NumPy · Pandas · Matplotlib · Seaborn · PyTorch · torchvision · TensorBoard · YOLOv5 · Roboflow · Streamlit · Google Colab

## Notes

- The notebooks were run in Google Colab, so their data paths point to Google Drive. Update the paths to run them locally.
- Datasets and trained model weights are not included because of their size.
