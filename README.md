# Internship Projects

This repository contains my completed **Elevvo Internship** machine learning tasks, implemented as a **multi-page [Streamlit](https://streamlit.io/) application**.  
The goal of the internship was to solve real-world ML problems across regression, classification, clustering, recommendation, forecasting, and computer vision.
I implemented **all core tasks** as interactive Streamlit pages, with optional extensions such as hyperparameter tuning, deep learning, and visualization dashboards.

<img width="1267" height="622" alt="ss" src="https://github.com/user-attachments/assets/6e3dda07-d077-4831-8e6c-6cb79b4cd464" />

---

## 📂 Tasks Implemented

- **Task 1: Student Score Prediction**  
  - Predict exam scores using linear regression on study-hours dataset.  
  - Includes data cleaning, visualization, and evaluation.  
  - *Bonus:* polynomial regression & feature selection.  

- **Task 2: Customer Segmentation**  
  - K-Means clustering on Mall Customer dataset.  
  - Visual exploration with PCA & 2D plots.  
  - *Bonus:* DBSCAN and cluster spending analysis.  

- **Task 3: Forest Cover Type Classification**  
  - Multi-class classification on UCI Covertype dataset.  
  - Random Forest/XGBoost with feature importance & confusion matrix.  
  - *Bonus:* class imbalance handling (SMOTE).  

- **Task 4: Loan Approval Prediction**  
  - Binary classification on Kaggle Loan dataset.  
  - Handles missing values & categorical encoding.  
  - Evaluated using precision, recall, and F1-score.  

- **Task 5: Movie Recommendation System**  
  - Collaborative filtering on MovieLens dataset.  
  - User- and item-based similarity recommendations.  
  - *Bonus:* SVD matrix factorization.  

- **Task 7: Sales Forecasting**  
  - Time-series forecasting on Walmart Sales dataset.  
  - SARIMAX & regression-based models with lag features.  
  - *Bonus:* rolling averages, XGBoost/LightGBM.  

- **Task 8: Traffic Sign Recognition**  
  - CNN model trained on GTSRB dataset.  
  - Real-time predictions on uploaded images.  
  - *Bonus:* data augmentation & MobileNet transfer learning.  

---

## 🖥️ Streamlit App Features

The repository includes a **multi-page Streamlit suite** integrating all tasks:

- **👥 Customer Segmentation** (clustering with KMeans)  
- **🎓 Student Segmentation** (student performance analysis)  
- **💳 Loan Approval** (Random Forest with live prediction editor)  
- **📈 Sales Forecasting** (robust SARIMAX with aggregation & resampling)  
- **🎬 Movie Recommendation** (user- and item-based recommenders)  
- **🚦 Traffic Sign Recognition** (CNN inference on uploaded images)  
- **🌲 Forest Cover Type** (wraps external script if available)

---

## ⚙️ Setup & Installation

```bash
# clone repository
git clone https://github.com/mominamashyam/elevvo-internship.git
cd elevvo-internship/streamlit-suite

# install dependencies
pip install -r requirements.txt

# run app
streamlit run app.py
```

> Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Datasets

- **Student Performance Factors** (Kaggle)  
- **Mall Customer Dataset** (Kaggle)  
- **UCI Covertype** (Forest Cover)  
- **Loan Approval Dataset** (Kaggle)  
- **MovieLens 100K** (Kaggle/GroupLens)  
- **Walmart Sales Forecast** (Kaggle)  
- **GTSRB Traffic Sign Dataset** (Kaggle)

---

This repository serves as both my Elevvo Internship submission and a comprehensive machine learning portfolio. It reflects my ability to design, implement, and deploy end-to-end ML solutions using modern tools and frameworks. I welcome feedback, suggestions, and collaboration opportunities.

