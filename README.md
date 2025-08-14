# Code4Cause-Hackathon


# Pneumonia Detection from Chest X-ray Images

## Overview

This project implements a **deep learning pipeline** to detect pneumonia from chest X-ray images. The system leverages Convolutional Neural Networks (CNNs) for image classification and provides a **user-friendly GUI** using Tkinter to visualize predictions with confidence scores.

It includes:

* Dataset preprocessing and augmentation
* CNN and InceptionV3 models for classification
* Training, validation, and evaluation
* Confusion matrix and classification report
* Real-time GUI for uploading X-rays and predicting pneumonia

---

## Features

* **High Accuracy CNN Model** for pneumonia detection
* **Tkinter GUI** with:

  * Image display
  * Prediction result with confidence
  * Visual progress bar
* **Mild and professional color theme** for better readability
* **Dynamic model loading** – uses the latest trained model automatically
* **Data Visualization** – training/validation accuracy, loss, and confusion matrix

---

## Project Structure

```
Detection-of-Pneumonia-from-Chest-X-Ray-Images/
│
├── code/
│   ├── data/
│   │   ├── input/
│   │   │   ├── train/
│   │   │   ├── val/
│   │   │   └── test/
│   │   └── output/
│   │       ├── figures/
│   │       └── models/
│   ├── GUI.py
│   └── train_model.py
│
├── README.md
└── requirements.txt
```

---

* Trains CNN/InceptionV3 on your dataset
* Saves the best model in `code/data/output/models/`
* Generates training plots and confusion matrices in `code/data/output/figures/`

### Launch GUI

```bash
python GUI.py
```

* Upload a chest X-ray image
* View prediction (`Normal` or `Pneumonia`)
* See confidence score and progress bar

---

## Dataset

* The dataset is organized as:

  * `train/Normal`
  * `train/Pneumonia`
  * `val/Normal`
  * `val/Pneumonia`
  * `test/Normal`
  * `test/Pneumonia`
* Images are resized to 150x150 for model input.

---

## Dependencies

* Python 3.10+
* TensorFlow / Keras
* OpenCV (`cv2`)
* Pillow (`PIL`)
* NumPy, Pandas
* Matplotlib, Seaborn
* scikit-learn, mlxtend
* Tkinter (for GUI)

---

## Results

* Confusion matrix and classification report available in `code/data/output/figures/`
* Accuracy and loss plots during training
* GUI provides real-time predictions with confidence

---

## Future Work

* Integrate Grad-CAM or feature visualization for interpretability
* Support batch prediction
* Deploy as a web application using Flask/Django

---

