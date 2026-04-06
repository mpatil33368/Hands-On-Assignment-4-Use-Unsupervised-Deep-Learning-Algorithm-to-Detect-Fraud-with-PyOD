# Fraud Detection using PyOD AutoEncoder

import numpy as np
import pandas as pd
from pyod.models.auto_encoder import AutoEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

# Load dataset
data = pd.read_csv("creditcard.csv")

print("Dataset Shape:", data.shape)

# Preprocessing
X = data.drop("Class", axis=1)
y = data["Class"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# Model
model = AutoEncoder(hidden_neurons=[64, 32, 32, 64],
                    epochs=20,
                    batch_size=32,
                    contamination=0.017)

model.fit(X_train)

# Predictions
y_pred = model.predict(X_test)
y_scores = model.decision_function(X_test)

# Evaluation
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

roc = roc_auc_score(y_test, y_scores)
print("\nROC-AUC Score:", roc)

print("\nSample Predictions:")
results = pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": y_pred[:10],
    "Anomaly Score": y_scores[:10]
})

print(results)
