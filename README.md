# Toxic vs Non-Toxic Classification - Machine Learning Project

## Overview
This repository contains a comprehensive machine learning notebook for binary classification to predict whether chemical/molecular samples are Toxic or Non-Toxic. The analysis addresses challenges of high-dimensional data and class imbalance.

## Dataset
- **File**: `data.csv`
- **Samples**: 171 rows
- **Features**: 1204 columns (1003 float64, 200 int64)
- **Target**: 'Class' column (NonToxic: 115 samples, Toxic: 56 samples)
- **Class Imbalance Ratio**: Approximately 2.05:1 (NonToxic:Toxic)

## Key Features of the Analysis

### 1. **Exploratory Data Analysis (EDA)**
- Class distribution visualization (bar and pie charts)
- Statistical summaries of features
- Missing value detection (none found)
- Constant feature detection (none found)

### 2. **Data Preprocessing**
- Feature selection using Variance Threshold + SelectKBest (ANOVA F-score)
- Dimensionality reduction: 1203 → 50 features (24x reduction)
- SMOTE (Synthetic Minority Over-sampling Technique) for class imbalance
- Train-test split with stratification (75-25 split)

### 3. **Modeling Approaches**
- **Random Forest Classifier** with tuned hyperparameters:
  - 350 estimators
  - Balanced class weights
  - Max depth: 21
  - OOB score enabled
- Pipeline architecture with scaling and resampling

### 4. **Evaluation Metrics**
- ROC-AUC
- F1-Score
- Balanced Accuracy
- Precision & Recall
- Confusion Matrix
- 5-fold Stratified Cross-Validation

## Results Summary
| Metric | Random Forest (CV) |
|--------|-------------------|
| ROC-AUC | 0.8221 (±0.0582) |
| F1-Score | 0.7142 (±0.0572) |
| Balanced Accuracy | 0.7154 (±0.0331) |
| Precision | 0.7124 (±0.0272) |
| Recall | 0.7340 (±0.1475) |
| Accuracy | 0.7151 (±0.0337) |

## Critical Findings
- **Test Set Performance Issue**: Final evaluation showed only 1 out of 11 Toxic samples correctly identified
- **High False Negative Rate**: Model struggles to detect Toxic samples effectively
- **Potential Data Leakage**: Feature selection performed before train-test split

## Dependencies
