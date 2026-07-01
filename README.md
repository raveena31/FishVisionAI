# 🐟 FishVisionAI

### AI-Powered Fish Detection, Species Classification, Disease Diagnosis & Biomass Estimation

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-111F68?style=for-the-badge)
![EfficientNet](https://img.shields.io/badge/EfficientNet-B3%20%7C%20B0-2E8B57?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-success?style=for-the-badge)

An end-to-end AI-powered computer vision application for **Fish Detection, Species Classification, Disease Diagnosis, and Biomass Estimation** using **YOLOv8, EfficientNet, PyTorch, and Streamlit**.

---

## 📖 Overview

FishVisionAI is a deep learning-based computer vision application designed to automate fish analysis from images. It integrates object detection and image classification models into a single pipeline that detects fish, classifies their species, diagnoses diseases, estimates fish length and biomass, and presents the results through an interactive Streamlit dashboard.

Whether for aquaculture, fisheries, or educational purposes, FishVisionAI demonstrates how multiple AI models can work together to provide accurate and efficient fish analysis.

---

# ✨ Features

- 🐟 Fish Detection using YOLOv8
- ✂️ Automatic Fish Cropping
- 🧬 Fish Species Classification
- 🦠 Fish Disease Diagnosis
- 📏 Fish Length Estimation
- ⚖️ Fish Biomass Estimation
- 📊 Interactive Streamlit Dashboard
- 📋 Prediction Summary Table
- 📈 Confidence Score Visualization
- 📄 Export Results as CSV
- 🖼️ Download Annotated Detection Images
- 📂 Modular AI Inference Pipeline

---

# 🏗️ System Workflow

```text
                 Input Image
                      │
                      ▼
         🐟 YOLOv8 Fish Detection
                      │
                      ▼
         ✂️ Automatic Fish Cropping
                      │
                      ▼
🧬 Species Classification (EfficientNet-B3)
                      │
                      ▼
🦠 Disease Classification (EfficientNet-B0)
                      │
                      ▼
📏 Fish Length & ⚖️ Biomass Estimation
                      │
                      ▼
      📊 Interactive Streamlit Dashboard
```

---

# 🧠 Models Used

| Module | Model |
|---------|-------|
| 🐟 Fish Detection | YOLOv8 |
| 🧬 Species Classification | EfficientNet-B3 |
| 🦠 Disease Classification | EfficientNet-B0 |
| ⚖️ Biomass Estimation | Species-Specific Length–Weight Formula |

---

# 📊 Model Performance

## 🐟 Fish Detection

**Model:** YOLOv8

### Capabilities

- ✅ Automatic Fish Localization
- ✅ Multiple Fish Detection
- ✅ Confidence Scoring
- ✅ Automatic Fish Cropping

---

## 🧬 Species Classification

**Model:** EfficientNet-B3

### Supported Species

- 🐠 Black Sea Sprat
- 🐟 Gilt-Head Bream
- 🐠 Horse Mackerel
- 🐟 Red Mullet
- 🐠 Red Sea Bream
- 🐟 Sea Bass
- 🦐 Shrimp
- 🐠 Striped Red Mullet
- 🐟 Trout

### Performance

| Metric | Score |
|---------|-------|
| Accuracy | **100.00%** |
| Precision | **100.00%** |
| Recall | **100.00%** |
| F1 Score | **100.00%** |

---

## 🦠 Disease Classification

**Model:** EfficientNet-B0

### Disease Classes

- ✅ Healthy Fish
- 🔴 Bacterial Red Disease
- 🦠 Aeromoniasis
- 🌊 Bacterial Gill Disease
- 🍄 Saprolegniasis
- 🪱 Parasitic Diseases
- 🧬 White Tail Disease

### Performance

| Metric | Score |
|---------|-------|
| Accuracy | **98.86%** |
| Precision | **98.89%** |
| Recall | **98.86%** |
| F1 Score | **98.86%** |

---

# 📱 Streamlit Dashboard

The application provides an easy-to-use dashboard with the following features:

- 📤 Upload Fish Images
- 🐟 Fish Detection Visualization
- 🧬 Species Prediction
- 🦠 Disease Prediction
- 📏 Estimated Fish Length
- ⚖️ Estimated Fish Biomass
- 📈 Detection Confidence
- 📈 Species Confidence
- 📈 Disease Confidence
- 📋 Prediction Summary Table
- 📄 CSV Export
- 🖼️ Download Annotated Detection Image

---

# 📸 Screenshots

## 🖥️ Dashboard

![Dashboard](assets/dashboard.png)

---

## 🐟 Prediction Output

![Prediction](assets/output_example.png)

---

## 📊 Results

![Results](assets/Screenshot%202026-06-30%20at%2012.02.49%E2%80%AFAM.png)

---

# 📂 Project Structure

```text
FishVisionAI/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── assets/
│   ├── dashboard.png
│   ├── output_example.png
│   └── Screenshot 2026-06-30 at 12.02.49 AM.png
│
├── models/
│   ├── best.pt
│   ├── best_species.pth
│   └── best_disease.pth
│
├── notebooks/
│   ├── Fish_Detection.ipynb
│   ├── Species_Classification.ipynb
│   └── Disease_Classification.ipynb
│
├── outputs/
│
├── uploads/
│
├── src/
│   ├── detector.py
│   ├── species_classifier.py
│   ├── disease_classifier.py
│   ├── biomass.py
│   └── inference.py
│
└── requirements.txt
```

---

# 📚 Training Pipeline

## 🐟 Fish Detection

- Dataset Preparation
- YOLOv8 Training
- Model Evaluation
- Prediction Testing

## 🧬 Species Classification

- Data Preprocessing
- Data Augmentation
- EfficientNet-B3 Training
- Validation
- Performance Evaluation

## 🦠 Disease Classification

- Disease Dataset Preparation
- EfficientNet-B0 Training
- Model Evaluation
- Prediction Testing

---

# 💻 Installation

### Clone the Repository

```bash
git clone https://github.com/raveena31/FishVisionAI.git
```

### Navigate to the Project

```bash
cd FishVisionAI
```

### Create a Virtual Environment

```bash
python -m venv venv
```

### Activate the Environment

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

---

# 🛠️ Technologies Used

- 🐍 Python
- 🔥 PyTorch
- 🎯 YOLOv8 (Ultralytics)
- 🧠 EfficientNet-B3
- 🧠 EfficientNet-B0
- 🌐 Streamlit
- 📷 OpenCV
- 🖼️ Pillow
- 🔢 NumPy
- 📊 Pandas
- 📈 Matplotlib
- 🤖 Scikit-learn

---

# 🚀 Future Enhancements

- 🎥 Real-Time Webcam Detection
- 📹 Video-Based Fish Monitoring
- ☁️ Cloud Deployment
- 📱 Mobile Application
- 📊 Improved Biomass Estimation
- 🐠 Support for Additional Fish Species
- 🦠 Expanded Disease Classification
- ⚡ Performance Optimization

---

# 🙏 Acknowledgements

This project utilizes the following open-source technologies:

- 🎯 Ultralytics YOLOv8
- 🔥 PyTorch
- 🌐 Streamlit
- 📷 OpenCV
- 🧠 EfficientNet
- 📚 Publicly Available Fish Datasets

Special thanks to the open-source community for providing excellent tools and datasets that made this project possible.

---

# 👨‍💻 Author

**Raveena V**

B.Tech – Computer Science and Engineering

📧 Feel free to connect and explore more AI & Computer Vision projects on GitHub.

---

# ⭐ Support

If you found this project helpful or interesting, consider giving it a **⭐ Star** on GitHub.

It helps support the project and motivates future improvements.