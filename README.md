# 🎗️ Breast Cancer Prediction Using Machine Learning

## 📌 Project Overview

This project focuses on developing a Machine Learning model to predict whether a breast tumor is **Benign** or **Malignant** using the Wisconsin Diagnostic Breast Cancer Dataset.

The project includes data analysis, preprocessing, feature selection, model training, evaluation, and deployment preparation through an interactive Streamlit dashboard.

## 🎯 Project Objectives

- Analyze breast cancer diagnostic data.
- Perform data preprocessing and exploratory data analysis (EDA).
- Select the 10 most informative features.
- Train and compare multiple Machine Learning algorithms.
- Evaluate model performance using appropriate classification metrics.
- Build an interactive prediction dashboard.

## 📊 Dataset

**Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC)

- Total Samples: 569
- Original Features: 30
- Target Variable: `diagnosis`
- Target Classes:
  - `B` – Benign
  - `M` – Malignant

The dataset contains numerical measurements computed from digitized images of fine needle aspirate (FNA) samples of breast masses.

**Dataset Source:** [UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

## ⚙️ Project Workflow

1. Data Loading and Exploration
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Data Visualization
5. Feature Scaling using StandardScaler
6. Feature Selection using SelectKBest and Mutual Information
7. Model Training and Comparison
8. Model Evaluation using Cross Validation
9. Final Model Training and Saving
10. Deployment using Streamlit

## 🧠 Machine Learning Models

The following algorithms were trained and compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest
- Gradient Boosting

**Selected Model:** Logistic Regression

## 🔍 Selected Features

Feature selection reduced the input variables from 30 to 10 important features:

1. `radius_mean`
2. `perimeter_mean`
3. `area_mean`
4. `concavity_mean`
5. `concave points_mean`
6. `area_se`
7. `radius_worst`
8. `perimeter_worst`
9. `area_worst`
10. `concave points_worst`

## 📈 Model Performance

Final model performance on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 96.49% |
| Recall | 92.86% |
| F1 Score | 95.12% |

Recall is particularly important in this project because the objective is to identify as many malignant cases as possible.

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## 📁 Project Structure

```text
Breast-Cancer-Prediction/
│
├── app.py
├── breast_cancer_model.pkl
├── scaler.pkl
├── features.pkl
├── requirements.txt
├── README.md
└── data.csv
```

## 🚀 Run Locally

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Navigate to the project folder:

```bash
cd Breast-Cancer-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## 🌐 Deployment

The application is designed for deployment using **Streamlit Community Cloud**.

## ⚠️ Disclaimer

This project is developed for educational and research purposes only. It is not intended to replace professional medical advice, diagnosis, or treatment.

## 👨‍💻 Author

**Machine Learning Project – Breast Cancer Prediction**

