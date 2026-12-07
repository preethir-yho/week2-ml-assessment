import pandas as pd
import numpy as np
import joblib

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder,OrdinalEncoder,FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

#load dataset
credit_data = fetch_ucirepo(id=350)

X = credit_data.data.features.copy()
y = credit_data.data.targets.iloc[:, 0]

# Rename dataset columns
X.columns = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
    "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4",
    "PAY_AMT5", "PAY_AMT6"
]

#missing values

missing_rows = X.sample(frac=0.02, random_state=42).index
X.loc[missing_rows,"LIMIT_BAL"] = np.nan

missing_rows_cat = X.sample(frac=0.2, random_state=10).index
X.loc[missing_rows_cat,"SEX"] = np.nan

#split data

X_train, X_test, y_train , y_test= train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


#KNN IMPUTER

numeric_raw = [
    col for col in X.columns
    if col not in ["ID", "SEX", "EDUCATION", "MARRIAGE"]
]

knn_imputer = KNNImputer(n_neighbors=5)

knn_result = knn_imputer.fit_transform(X_train[numeric_raw])

print("\nKNN IMPUTER")
print("Before imputation:", X_train[numeric_raw].shape)
print("After imputation:", knn_result.shape)


#FEATURE ENGINEERING

def feature_engineering(data):

    data = data.copy()

    # Feature 1: Age group
    data["age_group"] = data["AGE"] // 10

    # Feature 2: Credit limit and bill ratio
    data["credit_limit_bill_ratio"] = (
        data["LIMIT_BAL"] / (data["BILL_AMT1"].abs() + 1)
    )

    # Feature 3: Log transformation
    data["log_bill_amt1"] = np.log1p(data["BILL_AMT1"].abs())

    return data

categorical_columns = ["SEX", "MARRIAGE"]
ordinal_columns = ["EDUCATION"]

numeric_columns = [
    col for col in X.columns
    if col not in ["SEX", "MARRIAGE", "EDUCATION"]
]

numeric_columns += [
    "age_group",
    "credit_limit_bill_ratio",
    "log_bill_amt1"
]


#NUMERIC PREPROCESSING

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


#CATEGORICAL PREPROCESSING

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


#ORDINAL PREPROCESSING

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[[0, 1, 2, 3, 4, 5, 6]],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])


#COLUMN TRANSFORMER

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("ordinal", ordinal_pipeline, ordinal_columns)
])


#COMPLETE PIPELINE

model_pipeline = Pipeline([
    ("features", FunctionTransformer(
        feature_engineering,
        validate=False
    )),
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=2000))
])


#CROSS VALIDATION

cv_scores = cross_val_score(
    model_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCROSS VALIDATION")
print("Individual scores:", cv_scores)
print("Mean accuracy:", round(cv_scores.mean(), 3))
print("Standard deviation:", round(cv_scores.std(), 3))


#TRAIN MODEL

model_pipeline.fit(X_train, y_train)

print("\nPipeline trained successfully!")


#SAVE PIPELINE

joblib.dump(model_pipeline, "credit_default_pipeline.pkl")

print("Pipeline saved successfully!")


#pipeline load

loaded_pipeline = joblib.load("credit_default_pipeline.pkl")

print("Pipeline loaded successfully!")


#predict

new_customers = X_test.iloc[:3].copy()

predictions = loaded_pipeline.predict(new_customers)

print("\nPREDICTIONS FOR 3 CUSTOMERS")

for i in range(3):

    print("Customer", i + 1, ":", predictions[i])

    if predictions[i] == 1:
        print("Likely to default")
    else:
        print("Not likely to default")
