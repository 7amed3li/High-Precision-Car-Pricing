# 🚗 Car Price Intelligence System
### Intelligent Pricing Engine & Market Analysis Platform

![Project Status](https://img.shields.io/badge/Status-Senior_Project-blue) ![Python](https://img.shields.io/badge/Python-3.8%2B-yellow) ![ML](https://img.shields.io/badge/AI-XGBoost%20%7C%20CatBoost-green)

## 📌 Project Overview
This project is a sophisticated **Machine Learning-based Decision Support System** designed to solve the challenge of inaccurate vehicle valuation. Unlike traditional methods that rely on human intuition, this system leverages advanced ensemble learning algorithms to predict car prices with **>97% accuracy** (R² Score).

It serves as both a **technical demonstration** of Auto-ML capabilities and a **viable business tool** for dealerships, insurance companies, and individual sellers to ensure fair market pricing.

## 🚀 Key Features

### 🧠 Advanced AI Core
*   **Multi-Model Architecture:** Implements **Random Forest, Gradient Boosting, XGBoost, CatBoost, LightGBM, and Stacking Ensembles**.
*   **Auto-ML Engine:** Automatically trains all models, compares performance using Cross-Validation, and selects the absolute best predictor for the specific dataset.
*   **Smart Preprocessing:** Handles missing data, categorical encoding, and applies mathematical transformations (Log-Target) to handle non-linear market trends.

### 💼 Business Intelligence
*   **Price Prediction:** Instantly estimates the fair market value of any vehicle based on 20+ parameters (e.g., Horsepower, MPG, Brand Tier).
*   **Market Insights:** Visualizes **Feature Importance** to show users *why* a car is priced that way (e.g., "The price is high mainly because of the Turbo engine and Porsche brand").
*   **Scalability:** Tested on datasets ranging from **200 to 100,000+ records** with consistent performance.

### 🖥️ User Experience (GUI)
*   **Modern Interface:** Built with **PyQt5** featuring a dark, professional theme.
*   **Full Localization:** Complete support for **English and Turkish (Türkçe)** languages.
*   **Interactive Controls:** Real-time parameter tuning and dynamic plotting of results.

## 🛠️ Technology Stack
*   **Language:** Python
*   **GUI:** PyQt5 (Qt Framework)
*   **Machine Learning:** Scikit-Learn, XGBoost, CatBoost, LightGBM
*   **Data Processing:** Pandas, NumPy
*   **Visualization:** Matplotlib

## 📊 Performance Metrics
The system has been rigorously tested on synthetic datasets with complex non-linear relationships:
*   **R² Score:** ~0.978 (97.8% Variance Explained)
*   **Accuracy:** High precision on both economy and luxury vehicle segments.

## 🏁 How to Run
1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
2.  Run the application:
    ```bash
    python main.py
    ```
3.  Load a dataset (e.g., `car_price_medium_2k.csv`) and click **"Auto Select Best Model"**.

---
**Senior Year Project - Computer Engineering**
*Developed to bridge the gap between academic theory and real-world business applications.*
