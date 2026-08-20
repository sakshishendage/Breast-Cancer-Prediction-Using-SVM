# 🩺 Breast Cancer Prediction using Machine Learning

A machine learning project that predicts whether a breast tumor is **🟢 Benign or 🔴 Malignant** using the Breast Cancer dataset and **SVM**.

## 🔄 ML Pipeline

**📊 Dataset → 🧹 Data Preprocessing → ✂️ Train/Test Split → 📏 Feature Scaling → 🤖 SVM Model → 📈 Model Evaluation → 💾 Pickle Model → 🌐 Streamlit App**

## 🛠️ Technologies Used

* 🐍 Python
* 🐼 Pandas
* 🔢 NumPy
* 🤖 Scikit-learn
* 🎨 Streamlit
* 💾 Pickle

## 📁 Project Structure

```text
breast-cancer-prediction/
│
├── 🎨 app.py
├── 🤖 train_model.py
├── 🐍 main.py
├── 🐍 demo.py
├── 📊 breast_cancer.csv
├── 💾 model.pkl
└── ⚙️ .gitignore
```

## 🚀 How to Run

### 1️⃣ Install Dependencies

```bash
pip install pandas numpy scikit-learn streamlit
```

### 2️⃣ Train the Model 🤖

```bash
python train_model.py
```

This creates the `model.pkl` file.

### 3️⃣ Run the Streamlit App 🌐

```bash
streamlit run app.py
```

The application will open in your browser. 🎉

## ✨ Features

* 🩺 Breast cancer classification using SVM
* 🧹 Data preprocessing
* 📏 Feature scaling
* 🔄 Machine learning pipeline
* 💾 Model saved using Pickle
* 🎨 Interactive Streamlit web application
* 📊 User-friendly prediction interface

> ⚠️ **Disclaimer:** This project is for educational purposes and is not intended for medical diagnosis.
