
# AIML Assignment 9
# Bayesian Classifier on IRIS Dataset
# Gaussian Naive Bayes Classification

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# Step 1: Load the Iris dataset

iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

print("FIRST FIVE RECORDS:")
print(X.head())

print("\nDataset Shape:", X.shape)

print("\nTarget Classes:")
print(iris.target_names)

# Step 2: Preprocess and split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Step 3: Train Gaussian Naive Bayes model

model = GaussianNB()

model.fit(X_train, y_train)

print("\nGaussian Naive Bayes model trained successfully!")

# Step 4: Make predictions

y_pred = model.predict(X_test)

print("\nPREDICTED VALUES:")
print(y_pred)

# Step 5: Calculate accuracy

accuracy = accuracy_score(y_test, y_pred)

print("\nACCURACY:")
print(f"{accuracy * 100:.2f}%")

# Step 6: Display confusion matrix

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nCONFUSION MATRIX:")
print(cm)

cm_display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

cm_display.plot(cmap="Blues")
plt.title("Confusion Matrix - Gaussian Naive Bayes")
plt.tight_layout()
plt.show()

# Step 7: Calculate precision, recall and F1-score

precision = precision_score(
    y_test,
    y_pred,
    average="macro"
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro"
)

print("\nPRECISION:")
print(f"{precision:.4f}")

print("\nRECALL:")
print(f"{recall:.4f}")

print("\nF1-SCORE:")
print(f"{f1:.4f}")

# Step 8: Display classification report

print("\nCLASSIFICATION REPORT:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# Final result

print("\nASSIGNMENT COMPLETED SUCCESSFULLY!")
print("Model: Gaussian Naive Bayes")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
