
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score,
    precision_recall_curve, mean_absolute_error,
    mean_squared_error, r2_score
)

from sklearn.datasets import load_diabetes


# TASK 1 - LOAD BANK DATASET

credit_data = fetch_ucirepo(id=350)

X = credit_data.data.features.copy()
y = credit_data.data.targets.iloc[:, 0]

# Remove ID column if present
if "ID" in X.columns:
    X = X.drop(columns=["ID"])

# Rename columns if dataset has X1, X2, etc.
if list(X.columns) == [f"X{i}" for i in range(1, 24)]:
    X.columns = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
        "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
        "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4",
        "PAY_AMT5", "PAY_AMT6"
    ]

X = X.reset_index(drop=True)
y = y.reset_index(drop=True)

# Split data
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full, y_train_full,
    test_size=0.25, random_state=42, stratify=y_train_full
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# TASK 2 - PREPROCESSING

categorical_columns = ["SEX", "EDUCATION", "MARRIAGE"]

numeric_columns = [
    col for col in X.columns if col not in categorical_columns
]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])


# TASK 3 - CLASSIFICATION MODELS

models = {
    "Logistic Regression": Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=2000))
    ]),

    "Decision Tree": Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(random_state=42))
    ]),

    "Random Forest": Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            random_state=42, oob_score=True
        ))
    ]),

    "XGBoost": Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(
            eval_metric="logloss",
            random_state=42
        ))
    ])
}


# TASK 4 - GRID SEARCH FOR RANDOM FOREST

print("\nRandom Forest Grid Search")

rf_parameters = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10],
    "model__min_samples_split": [2, 5]
}

rf_search = GridSearchCV(
    models["Random Forest"],
    rf_parameters,
    cv=3,
    scoring="f1",
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("Best RF Parameters:", rf_search.best_params_)
print("Best RF Score:", rf_search.best_score_)

models["Random Forest"] = rf_search.best_estimator_


# RANDOMIZED SEARCH FOR XGBOOST

print("\nXGBoost Randomized Search")

xgb_parameters = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [3, 4, 5, 6],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0]
}

xgb_search = RandomizedSearchCV(
    models["XGBoost"],
    xgb_parameters,
    n_iter=15,
    cv=3,
    scoring="f1",
    random_state=42,
    n_jobs=-1
)

xgb_search.fit(X_train, y_train)

print("Best XGBoost Parameters:", xgb_search.best_params_)
print("Best XGBoost Score:", xgb_search.best_score_)

models["XGBoost"] = xgb_search.best_estimator_


# TRAIN OTHER MODELS

models["Logistic Regression"].fit(X_train, y_train)
models["Decision Tree"].fit(X_train, y_train)


# TASK 5 - CLASSIFICATION METRICS

print("\nCLASSIFICATION EVALUATION")

validation_results = []

for name, model in models.items():

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    validation_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "ROC-AUC": roc_auc_score(
            y_val, model.predict_proba(X_val)[:, 1]
        )
    })


# TASK 6 - ROC CURVES FOR 3 MODELS

plt.figure(figsize=(8, 6))

roc_models = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost"
]

for name in roc_models:

    model = models[name]

    probabilities = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_val, probabilities)
    auc = roc_auc_score(y_val, probabilities)

    plt.plot(fpr, tpr, label=f"{name} AUC = {auc:.3f}")

plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.savefig("task4_roc_curve.png")
plt.show()


# TASK 7 - FIND DECISION THRESHOLD

best_model_name = max(
    validation_results,
    key=lambda item: item["ROC-AUC"]
)["Model"]

best_model = models[best_model_name]

probabilities = best_model.predict_proba(X_val)[:, 1]

precision_values, recall_values, thresholds = precision_recall_curve(
    y_val, probabilities
)

valid_thresholds = np.where(recall_values[:-1] >= 0.75)[0]

if len(valid_thresholds) > 0:

    best_threshold_index = valid_thresholds[-1]

    threshold = thresholds[best_threshold_index]

    threshold_predictions = (
        probabilities >= threshold
    ).astype(int)

    print("\nDECISION THRESHOLD")
    print("Selected Model:", best_model_name)
    print("Threshold:", threshold)
    print("Recall:", recall_score(y_val, threshold_predictions))
    print("Precision:", precision_score(
        y_val, threshold_predictions, zero_division=0
    ))

else:
    print("\nNo threshold achieved 75% recall.")


# TASK 8 - REGRESSION AND MEAN BASELINE

print("\nREGRESSION EVALUATION")

diabetes = load_diabetes()

X_reg = diabetes.data
y_reg = diabetes.target

X_train_reg, X_val_reg, y_train_reg, y_val_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

regression_model = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

regression_model.fit(X_train_reg, y_train_reg)

reg_predictions = regression_model.predict(X_val_reg)

baseline_predictions = np.full(
    len(y_val_reg), y_train_reg.mean()
)

print("\nLinear Regression")
print("MAE:", mean_absolute_error(y_val_reg, reg_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_val_reg, reg_predictions)))
print("R2:", r2_score(y_val_reg, reg_predictions))

print("\nMean Baseline")
print("MAE:", mean_absolute_error(y_val_reg, baseline_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_val_reg, baseline_predictions)))
print("R2:", r2_score(y_val_reg, baseline_predictions))


# TASK 9 - FINAL TEST EVALUATION
# Select best model using validation ROC-AUC

print("\nBEST MODEL:", best_model_name)

best_model.fit(X_train_full, y_train_full)

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= threshold
).astype(int)

print("\nFINAL TEST RESULTS")
print("Best Model:", best_model_name)
print("Accuracy:", accuracy_score(y_test, test_predictions))
print("Precision:", precision_score(y_test, test_predictions, zero_division=0))
print("Recall:", recall_score(y_test, test_predictions, zero_division=0))
print("F1 Score:", f1_score(y_test, test_predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_test, test_probabilities))

print("\nFinal Confusion Matrix")
print(confusion_matrix(y_test, test_predictions))


# SAVE RESULTS

results = pd.DataFrame(validation_results)
results.to_csv("task4_classification_results.csv", index=False)

print("\nResults saved successfully.")
