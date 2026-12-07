
# WEEK 2 - TASK 1
# Concepts, Splits and Leakage

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline


# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

credit_data = fetch_ucirepo(id=350)

X = credit_data.data.features
y = credit_data.data.targets.iloc[:, 0]

# Remove customer ID
X = X.drop(columns=["ID"], errors="ignore")

print("Dataset loaded:", X.shape)



X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\nDATA SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)



depths = [1, 3, 5, 10, None]

train_scores = []
val_scores = []

print("\nDECISION TREE RESULTS")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_prediction = model.predict(X_train)
    val_prediction = model.predict(X_val)

    train_accuracy = accuracy_score(y_train, train_prediction)
    val_accuracy = accuracy_score(y_val, val_prediction)

    train_scores.append(train_accuracy)
    val_scores.append(val_accuracy)

    print(
        f"Depth {depth}: "
        f"Train {train_accuracy:.2f} "
        f"Validation {val_accuracy:.2f}"
    )


# Plot train vs validation accuracy

plt.figure(figsize=(8, 5))

plt.plot(
    ["1", "3", "5", "10", "None"],
    train_scores,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    ["1", "3", "5", "10", "None"],
    val_scores,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Decision Tree Depth")
plt.ylabel("Accuracy")
plt.title("Overfitting - Decision Tree")
plt.legend()
plt.grid()
plt.show()


log_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

cv_scores = cross_val_score(
    log_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCROSS VALIDATION RESULTS")

print("Individual scores:", cv_scores)

print("Mean:", round(cv_scores.mean(), 3))

print("Standard Deviation:", round(cv_scores.std(), 3))

#Scaling before splitting

scaler = StandardScaler()

X_scaled_wrong = scaler.fit_transform(X)

X_wrong_train, X_wrong_val, y_wrong_train, y_wrong_val = train_test_split(
    X_scaled_wrong,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

wrong_model = LogisticRegression(max_iter=2000)

wrong_model.fit(X_wrong_train, y_wrong_train)

wrong_prediction = wrong_model.predict(X_wrong_val)

wrong_accuracy = accuracy_score(y_wrong_val, wrong_prediction)


#Split first, scale using training data only

X_leak_train, X_leak_val, y_leak_train, y_leak_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

correct_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

correct_model.fit(X_leak_train, y_leak_train)

correct_prediction = correct_model.predict(X_leak_val)

correct_accuracy = accuracy_score(y_leak_val, correct_prediction)


print("\nDATA LEAKAGE COMPARISON")

print("Wrong scaling accuracy:", round(wrong_accuracy, 3))

print("Correct scaling accuracy:", round(correct_accuracy, 3))


print("\nSUPERVISED VS UNSUPERVISED")

problems = {
    "Spam Detection": "Supervised Learning",
    "Customer Segmentation": "Unsupervised Learning",
    "House Price Prediction": "Supervised Learning",
    "Anomaly Detection": "Unsupervised Learning"
}

for problem, method in problems.items():
    print(problem, ":", method)


print("\nMACHINE LEARNING WORKFLOW")

workflow = [
    "1. Collect Data",
    "2. Explore Data",
    "3. Clean and Preprocess Data",
    "4. Split Data into Train, Validation and Test",
    "5. Select and Train Model",
    "6. Evaluate and Tune Model",
    "7. Deploy Model and Monitor Performance"
]

for step in workflow:
    print(step)
