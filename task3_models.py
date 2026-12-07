
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import load_wine
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Logistic Regression
lr = LogisticRegression(max_iter=5000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# Decision Tree
dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_test)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    oob_score=True,
    random_state=42
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)


# XGBoost 

X_train_xgb, X_val_xgb, y_train_xgb, y_val_xgb = train_test_split(
    X_train, y_train, test_size=0.2, random_state=42,
    stratify=y_train
)

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=3,
    eval_metric="logloss",
    early_stopping_rounds=10,
    random_state=42
)

xgb.fit(
    X_train_xgb,
    y_train_xgb,
    eval_set=[(X_val_xgb, y_val_xgb)],
    verbose=False
)

xgb_pred = xgb.predict(X_test)

print("XGBoost Accuracy:", accuracy_score(y_test, xgb_pred))
print("Best Iteration:", xgb.best_iteration)

# Compare models
print("Classification Results")
print("-------")

print("Logistic Regression:", accuracy_score(y_test, lr_pred))
print("Decision Tree:", accuracy_score(y_test, dt_pred))
print("Random Forest:", accuracy_score(y_test, rf_pred))

print("Random Forest OOB Score:", rf.oob_score_)

# Random Forest feature importance
rf_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

rf_importance = rf_importance.sort_values(
    by="Importance", ascending=False
)

print("\nRandom Forest Top 5 Features")
print(rf_importance.head(5))


# XGBoost feature importance
xgb_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": xgb.feature_importances_
})

xgb_importance = xgb_importance.sort_values(
    by="Importance", ascending=False
)

print("\nXGBoost Top 5 Features")
print(xgb_importance.head(5))

# Compare predictions for 5 customers

predictions = rf.predict(X_test[:5])
probabilities = rf.predict_proba(X_test[:5])

print("\nPredictions for 5 Customers")

for i in range(5):
    print("\nCustomer:", i + 1)
    print("Predicted Class:", predictions[i])
    print("Probability:", probabilities[i])


# Regression

data = load_diabetes()

X_reg = pd.DataFrame(data.data, columns=data.feature_names)
y_reg = data.target

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Lasso": make_pipeline(StandardScaler(), Lasso(alpha=0.1))
}

print("\nRegression Results")
print("------------------")

for name, model in models.items():
    model.fit(X_train_reg, y_train_reg)
    predictions = model.predict(X_test_reg)

    print("\n", name)
    print("MSE:", mean_squared_error(y_test_reg, predictions))
    print("R2 Score:", r2_score(y_test_reg, predictions))


# Compare coefficients

coefficients = pd.DataFrame({
    "Feature": X_reg.columns,
    "Linear Regression": models["Linear Regression"].named_steps["linearregression"].coef_,
    "Ridge": models["Ridge"].named_steps["ridge"].coef_,
    "Lasso": models["Lasso"].named_steps["lasso"].coef_
})

print("\nCoefficient Comparison")
print(coefficients)

lasso_coefficients = models["Lasso"].named_steps["lasso"].coef_

print("\nLasso Zero Coefficients:", sum(lasso_coefficients == 0))


# Clustering

data = load_wine()

X_cluster = pd.DataFrame(data.data, columns=data.feature_names)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

inertia_values = []

print("\nClustering Results")
print("------------------")

for k in range(2, 9):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_scaled)

    inertia_values.append(kmeans.inertia_)

    score = silhouette_score(X_scaled, clusters)

    print("K:", k)
    print("Inertia:", kmeans.inertia_)
    print("Silhouette Score:", score)


# Elbow Method Graph

plt.plot(range(2, 9), inertia_values, marker="o")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.savefig("elbow_method.png")
plt.show()


# Final customer segmentation using K=3

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
X_cluster["Cluster"] = kmeans.fit_predict(X_scaled)

print("\nCustomer Segments")
print(X_cluster["Cluster"].value_counts())

print("\nCluster Average Values")
print(X_cluster.groupby("Cluster").mean())


# Classification comparison table

classification_results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, xgb_pred)
    ]
})

print("\nClassification Model Comparison")
print(classification_results)

classification_results.to_csv("classification_results.csv", index=False)


# Classification comparison graph

plt.figure()
plt.bar(classification_results["Model"], classification_results["Accuracy"])
plt.title("Classification Model Comparison")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("classification_comparison.png")
plt.show()


# Regression comparison table

regression_results = []

for name, model in models.items():
    predictions = model.predict(X_test_reg)

    regression_results.append({
        "Model": name,
        "MSE": mean_squared_error(y_test_reg, predictions),
        "R2 Score": r2_score(y_test_reg, predictions)
    })

regression_results = pd.DataFrame(regression_results)

print("\nRegression Model Comparison")
print(regression_results)

regression_results.to_csv("regression_results.csv", index=False)


# Regression comparison graph

plt.figure()
plt.bar(regression_results["Model"], regression_results["R2 Score"])
plt.title("Regression Model Comparison")
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.tight_layout()
plt.savefig("regression_comparison.png")
plt.show()


