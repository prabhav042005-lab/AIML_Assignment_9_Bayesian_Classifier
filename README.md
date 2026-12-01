
# AIML Assignment 9 - Bayesian Classifier on IRIS Dataset

## Aim

Implement and evaluate a Bayesian classifier on the IRIS dataset and analyse performance using Accuracy, Confusion Matrix, Precision and Recall.

## Problem Statement

Implement and evaluate a Bayesian classifier on the IRIS dataset and analyse performance using Accuracy, Confusion Matrix, Precision and Recall.

## Theory

### 1. Naive Bayes Classifier

Naive Bayes is a probabilistic classifier based on Bayes' Theorem with a strong assumption of feature independence.

It is especially effective for text classification and works well on many real-world problems.

### 2. Bayes' Theorem

P(C|X) = P(X|C) * P(C) / P(X)

Where:

- P(C|X): Posterior probability of class C given predictor X.
- P(X|C): Likelihood.
- P(C): Prior probability of class.
- P(X): Evidence (constant for all classes).

### 3. Naive Assumption

Naive Bayes assumes all features are independent given the class.

P(X|C) = P(x1|C) * P(x2|C) * ... * P(xn|C)

### 4. Gaussian Naive Bayes

Gaussian Naive Bayes is a type of Naive Bayes classifier that assumes numerical features follow a Gaussian (Normal) distribution.

It is suitable for the Iris dataset because its features are numerical.

## Evaluation Metrics Explained

### 1. Accuracy

Measures the overall correctness of the model.

Accuracy = Correct Predictions / Total Predictions

### 2. Confusion Matrix

A matrix showing actual versus predicted classes to assess classification quality for each class.

### 3. Precision

For a class, how many of the predicted instances were correct.

Precision = TP / (TP + FP)

### 4. Recall (Sensitivity)

For a class, how many of the actual instances were correctly predicted.

Recall = TP / (TP + FN)

### 5. F1-Score

F1-Score is the harmonic mean of Precision and Recall.

F1-Score = 2 * (Precision * Recall) / (Precision + Recall)

## Dataset Information

**Dataset Name:** Iris Dataset

**Dataset Source:** Scikit-learn

**Dataset Loading Function:** load_iris()

The Iris dataset contains:
- 150 records.
- 4 numerical features.
- 3 flower classes:
  - Setosa
  - Versicolor
  - Virginica

## Libraries Used

- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Workflow

1. Import libraries.
2. Load Iris dataset.
3. Preprocess data (if needed).
4. Split data into training and testing sets.
5. Train Naive Bayes model.
6. Make predictions.
7. Evaluate using:
   - Accuracy
   - Confusion Matrix
   - Precision and Recall
   - F1-Score

## Project Structure

```text
AIML_Assignment_9_Bayesian_Classifier/
|
|-- main.py
|-- README.md
```

## Installation

Install the required libraries:

```bash
python -m pip install pandas numpy matplotlib scikit-learn
```

## Execution

Run the program in VS Code terminal:

```bash
python main.py
```

## Expected Output

- First five records of the Iris dataset.
- Dataset shape.
- Training and testing data shapes.
- Gaussian Naive Bayes model training confirmation.
- Predicted values.
- Accuracy score.
- Confusion matrix.
- Precision score.
- Recall score.
- F1-Score.
- Classification report.

## Viva Questions and Answers

### Q1. Explain Bayes' Theorem and describe how it is used in the Naive Bayes classification algorithm.

Bayes' Theorem is a mathematical formula used to calculate the probability of an event based on prior knowledge.

Formula:

P(C|X) = P(X|C) * P(C) / P(X)

Naive Bayes uses this theorem to calculate the probability of each class and predicts the class with the highest probability.

### Q2. What is the Naive Bayes classifier? Explain its working principle and the assumption of feature independence.

Naive Bayes is a supervised machine learning classification algorithm based on Bayes' Theorem.

Working:
1. Calculates prior probabilities of classes.
2. Calculates the likelihood of features.
3. Uses Bayes' Theorem to calculate posterior probabilities.
4. Selects the class with the highest probability.

Feature independence means that the algorithm assumes each feature is independent of the other features when the class is known.

### Q3. What is a Confusion Matrix? Explain its importance in evaluating the performance of a classification model.

A Confusion Matrix is a table that compares actual and predicted values.

It helps identify correct and incorrect predictions for each class.

It contains:
- True Positive (TP): Correct positive prediction.
- True Negative (TN): Correct negative prediction.
- False Positive (FP): Incorrect positive prediction.
- False Negative (FN): Incorrect negative prediction.

For multiclass classification, it displays the prediction results separately for each class.

### Q4. Define Accuracy, Precision, Recall, and F1-Score. Explain how these performance metrics are used to evaluate a classification model.

**Accuracy:** Measures the overall percentage of correct predictions.

Accuracy = Correct Predictions / Total Predictions

**Precision:** Measures how many predicted positive instances are actually positive.

Precision = TP / (TP + FP)

**Recall:** Measures how many actual positive instances are correctly identified.

Recall = TP / (TP + FN)

**F1-Score:** Harmonic mean of Precision and Recall.

F1-Score = 2 * (Precision * Recall) / (Precision + Recall)

These metrics help evaluate the correctness and performance of a classification model.

### Q5. Discuss the advantages and limitations of the Naive Bayes classification algorithm.

**Advantages:**
1. Simple and easy to implement.
2. Fast training and prediction.
3. Works well with large datasets.
4. Requires less training data.
5. Suitable for multiclass classification.

**Limitations:**
1. Assumes features are independent.
2. Performance may decrease when features are highly correlated.
3. Zero-frequency problems can occur when a category is not present in training data.
4. Probability estimates may not always be accurate.

## Conclusion

In this experiment, we implemented a Naive Bayes Classifier on the Iris dataset using Gaussian Naive Bayes.

The model was evaluated using accuracy, confusion matrix, precision and recall.

The model achieved high accuracy (around 97-98%), with excellent precision and recall across all three flower classes (Setosa, Versicolor, Virginica).

This shows that Naive Bayes, despite its simple assumptions of feature independence, performs surprisingly well on structured datasets with clearly distinguishable classes.

It is efficient, interpretable, and a great baseline for many classification problems.

## Author

**Name:** Prabhav

**Branch:** B.Tech Computer Science and Engineering

**University:** MIT ADT University, Pune

**Assignment:** 9
