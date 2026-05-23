# Product Rating Prediction

## Overview

This project builds a predictive regression model to analyze Sephora's product catalog and predict product ratings based on various product features. Multiple machine learning models are compared to identify the best performer for rating prediction.

## Problem Statement

The goal is to create a robust regression model that can accurately predict product ratings using features such as brand, category, number of reviews, love count, price, value price, and marketing flags.

## Objective

- Compare multiple regression algorithms:
  - Linear Regression
  - K-Nearest Neighbors (KNN)
  - Support Vector Machine (SVM)
  - Decision Tree
  - Random Forest
  - XGBoost
  - AdaBoost
  - Gradient Boosting
  - LightGBM

- Evaluate models using **R² Score** and **Mean Squared Error (MSE)**
- Select the best-performing model based on test set performance

## Dataset

- **Source:** `sephora_website_dataset.csv`
- **Number of records:** 9,168
- **Features:** 21 columns including `brand`, `category`, `number_of_reviews`, `love`, `price`, `value_price`, `MarketingFlags`, `online_only`, `exclusive`, `limited_edition`, `limited_time_offer`, etc.
- **Target variable:** `rating` (float, 0.0–5.0)

## Key Steps in the Notebook

### 1. Data Loading & Exploration
- Load CSV and inspect first rows, data types, missing values, duplicates.
- Generate summary statistics and check cardinality of categorical features.

### 2. Feature Engineering
- Split features (X) and target (y)
- Drop high-cardinality columns (`URL`, `id`, `name`, `details`, `ingredients`, `how_to_use`, `size`, `options`, `MarketingFlags_content`)
- Split data into training (80%) and test (20%) sets with stratification on target
- Handle outliers using **Winsorization** (IQR method with fold=3) for skewed features (`number_of_reviews`, `love`, `price`, `value_price`)
- Transform numerical features using **MinMaxScaler**
- Encode categorical features using **OneHotEncoder**
- Build a `ColumnTransformer` pipeline for preprocessing

### 3. Model Training & Evaluation
Each model is wrapped in a scikit-learn `Pipeline` with the same preprocessing steps. Performance metrics are obtained via 5-fold cross-validation on the training set, then final evaluation on the test set.

## Results

| Model | R² Score (Test) | MSE (Test) | Training Time (s) |
|-------|----------------|------------|-------------------|
| Linear Regression | -0.2115 | 1.2324 | 0.12 |
| KNN | 0.0443 | 0.9721 | 0.05 |
| SVM | 0.0463 | 0.9701 | 8.21 |
| Decision Tree | 0.5596 | 0.4480 | 0.69 |
| Random Forest | 0.7211 | 0.2837 | 27.55 |
| XGBoost | 0.2631 | 0.7496 | 0.71 |
| AdaBoost | 0.6567 | 0.3492 | 0.30 |
| Gradient Boosting | 0.7289 | 0.2758 | 1.02 |
| **LightGBM** | **0.7441** | **0.2603** | **0.19** |

**Best Model:** LightGBM achieved the highest R² score (0.7441) and lowest MSE (0.2603) on the test set, with fast training time.

