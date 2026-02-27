# Real-Time Driver Behavior Detection Using Hybrid Deep Learning

A  deep learning system for real-time driver behavior detection using a modified GoogLeNet (Hybrid DB Model) with temporal smoothing and autonomous transfer control simulation.

---

## 📌 Overview

This project implements a real-time driver monitoring system capable of detecting:

- Normal
- Drinking/Eating
- Drowsy
- Injured
- Depressed
- Calling

The system integrates:

✔ Transfer Learning (GoogLeNet backbone)  
✔ Hybrid Fully Connected Head  
✔ LeakyReLU activation  
✔ Batch Normalization  
✔ Dropout Regularization  
✔ Temporal EMA Smoothing  
✔ Stability Gating  
✔ Real-Time FPS Reporting  
✔ Autonomous Transfer Control Simulation  
✔ Runtime Logging  

---

## 🧠 Model Architecture

### Hybrid DB Model

Backbone:
- Pretrained GoogLeNet (ImageNet weights)

Custom Head:
- Linear(1024 → 512)
- BatchNorm
- LeakyReLU
- Dropout
- Linear(512 → 256)
- BatchNorm
- LeakyReLU
- Dropout
- Linear(256 → 6)

Loss:
- CrossEntropyLoss

Optimizer:
- SGD (momentum=0.9) 

---

## 📂 Dataset

The dataset used in this study is available at:

🔗 https://drive.google.com/file/d/1bjvFV5WHPd3zcoqZNuPUfxinUZzI-yOU/view?usp=sharing

### Classes

1. Normal
2. Drinking_Eating
3. Drowsy
4. Injured
5. Depressed
6. Calling

---
## Dataset Structure

After downloading and extracting, organize the dataset.
If your dataset is not pre-split, create a 70/20/10 split:
- 70% Train
- 20% Test
- 10% Validation


## 🔮 Future Extensions

- Grad-CAM Explainability
- Temporal LSTM Module
- Multi-camera support
- Edge-device deployment (Jetson)
- Illumination robustness testing
- Cross-dataset validation
