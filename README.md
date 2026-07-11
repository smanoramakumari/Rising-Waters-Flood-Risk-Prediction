# 🌊 Rising Waters: A Machine Learning Approach to Flood Prediction

An intelligent, machine learning-powered flood warning and prediction system. Built with Python, Scikit-learn, XGBoost, and Flask, this system predicts flood risk based on real-time meteorological observations.

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Architecture & Tech Stack](#-architecture--tech-stack)
- [Features](#-features)
- [Model Performance](#-model-performance)
- [Getting Started](#-getting-started)
- [Usage Scenarios](#-usage-scenarios)
- [Project Structure](#-project-structure)

---

## 🌊 Project Overview
Floods are among the most devastating natural disasters. Early warning is critical to saving lives and allocating emergency response resources. This project leverages historical meteorological data to build and evaluate four classification models to identify high flood risks before they occur. 

The best-performing model is deployed inside a responsive Flask web application featuring a premium dark theme and glassmorphism interface.

---

## 🛠️ Architecture & Tech Stack

The application is structured into 5 distinct layers:
1. **User Layer**: Web Browser (HTML5, Vanilla CSS, JS with smooth transitions and ripple effects).
2. **Presentation Layer**: Responsive Dashboard, Input Form, and Color-coded Results Pages (Red for Alert, Green for Safe).
3. **Application Layer**: Flask backend handling form validation, scaling pipeline execution, and model prediction.
4. **ML Layer**: Pre-trained Random Forest classifier (`model.pkl`) and `StandardScaler` (`scaler.pkl`).
5. **Data Layer**: Processing pipeline covering imputation of missing values, outlier treatment, and stratified train/test splitting.

### Core Technologies
- **Python 3.13**
- **Flask 3.1** (Web framework)
- **Scikit-learn 1.9** & **XGBoost 3.3** (Model training)
- **Pandas & NumPy** (Data processing)
- **Matplotlib & Seaborn** (Exploratory Data Analysis)

---

## 🧠 Features

The system evaluates **10 meteorological parameters** to perform predictions:
- **Rainfall Metrics**: Annual Rainfall (mm), Monsoon Rainfall (mm), Winter Rainfall (mm), and Spring Rainfall (mm).
- **Climate Indicators**: Temperature (°C), Humidity (%), and Cloud Cover (%).
- **Hydrological Readings**: River Discharge (m³/s) and Water Level (m).
- **Geographical Factors**: Elevation (m).

---

## 📈 Model Performance

Four classification algorithms were compared on a test set (stratified 80/20 train/test split):

| Classification Algorithm | Accuracy | Status |
| :--- | :---: | :---: |
| **Random Forest Classifier** | **95.67%** | 🏆 **Deployed** |
| XGBoost Classifier | 95.33% | Deactivated |
| K-Nearest Neighbors (KNN) | 95.33% | Deactivated |
| Decision Tree Classifier | 92.33% | Deactivated |

*Full analysis reports and plots (confusion matrices, feature importances, correlation heatmaps) can be found under `notebooks/plots/`.*

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.13+ installed on your system.

### Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/smanoramakumari/Rising-Waters-Flood-Risk-Prediction.git
   cd Rising-Waters-Flood-Risk-Prediction
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # On Windows:
   .venv\Scripts\activate
   # On macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Generate the Dataset & Train Models:**
   ```bash
   # Generate realistic synthetic dataset
   python data/generate_dataset.py

   # Perform EDA and save plots
   python notebooks/eda.py

   # Train and save the best model
   python src/train_model.py
   ```

5. **Run the Flask Web App:**
   ```bash
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your web browser to access the prediction portal.

---

## 📖 Usage Scenarios

### Scenario 1: Early Flood Warning & Evacuation
A meteorologist inputs rainfall, cloud cover, and current river water levels. The Random Forest model processes the features, predicts a high likelihood of flooding, and displays the warning along with an emergency alert checklist (evacuation recommendations, medical alerts).

### Scenario 2: Disaster Response Resource Allocation
A disaster relief coordinator uses the dashboard to monitor multiple districts during monsoon season. By entering local weather metrics, they can immediately prioritize where to deploy rescue boats and medical kits.

---

## 📂 Project Structure

```
Rising-Waters-Flood-Risk-Prediction/
├── app.py                     # Flask web server
├── requirements.txt           # Python dependencies
├── Procfile                   # Cloud platform process configuration
├── manifest.yml               # IBM Cloud Foundry manifest
├── runtime.txt                # Python runtime specification
├── .gitignore
├── data/
│   ├── generate_dataset.py    # Generates synthetic data with correlated weather patterns
│   └── floods.csv             # Resulting dataset
├── notebooks/
│   ├── eda.py                 # Core analysis script generating visual assets
│   └── plots/                 # Saved EDA and model performance charts
├── src/
│   ├── preprocessing.py       # Imputation, outlier clipping, and scaling pipeline
│   └── train_model.py         # Multi-model training and evaluation script
├── models/
│   ├── model.pkl              # Deployed Random Forest model
│   ├── scaler.pkl             # Fitted StandardScaler object
│   └── metadata.pkl           # Saved model parameters & comparison scores
├── static/
│   ├── css/
│   │   └── style.css          # Dark-theme layout, glassmorphism, responsive styles
│   └── js/
│       └── main.js            # Validation, ripple effects, and bar transitions
└── templates/
    ├── base.html              # Layout skeleton with navbar and footer
    ├── home.html              # Interactive stats dashboard
    ├── predict.html           # 10-feature weather form
    ├── result_flood.html      # Red/Orange danger warning screen
    ├── result_no_flood.html   # Green/Blue safe condition screen
    └── about.html             # Model metrics comparison matrix
```
