# Fraud Detection using PyOD AutoEncoder

## Overview

This project detects fraudulent credit card transactions using an
AutoEncoder model from PyOD.

## Dataset

Download the dataset from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

## Technologies

-   Python
-   PyOD
-   Scikit-learn
-   Pandas

## Installation

Install dependencies:

    pip install numpy pandas scikit-learn pyod

## How to Run

1.  Place the dataset (creditcard.csv) in the project folder
2.  Run the script:

```{=html}
<!-- -->
```
    python fraud_detection_autoencoder.py

## Output

-   Classification Report
-   ROC-AUC Score
-   Sample Predictions

## Notes

AutoEncoder detects anomalies using reconstruction error and works well
for imbalanced datasets.
