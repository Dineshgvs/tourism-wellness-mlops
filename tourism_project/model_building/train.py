"""Train, tune and track models with MLflow, then register the best one on the Hugging Face Model Hub.

Data: uses the local train/test split if prep.py has just created it, otherwise downloads it from the Hub.
Uploads to the Hub are skipped when HF_TOKEN is not set.
"""
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from sklearn.compose import make_column_transformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
THRESHOLD = 0.45
TARGET = "ProdTaken"
DATA_DIR = "tourism_project/data"
MODEL_DIR = "tourism_project/model_building"
MODEL_FILE = "best_tourism_model_v1.joblib"
METADATA_FILE = "app_metadata.json"

token = os.getenv("HF_TOKEN")
api = HfApi(token=token) if token else None
user = api.whoami()["name"] if api is not None else None
DATASET_REPO = f"{user}/tourism-dataset" if user else None
MODEL_REPO = f"{user}/tourism-wellness-model" if user else None


def load_split(name: str) -> pd.DataFrame:
    local_path = os.path.join(DATA_DIR, f"{name}.csv")
    if os.path.exists(local_path):
        return pd.read_csv(local_path)
    if DATASET_REPO is None:
        raise FileNotFoundError(f"{local_path} not found and HF_TOKEN is not set. Run prep.py first.")
    return pd.read_csv(hf_hub_download(DATASET_REPO, f"{name}.csv", repo_type="dataset", token=token))


# ------------------------------------------------------------------ data
train_df = load_split("train")
test_df = load_split("test")

numeric_features = ["Age", "CityTier", "NumberOfPersonVisiting", "PreferredPropertyStar",
                    "NumberOfTrips", "Passport", "OwnCar", "NumberOfChildrenVisiting",
                    "MonthlyIncome", "PitchSatisfactionScore", "NumberOfFollowups", "DurationOfPitch"]
categorical_features = ["TypeofContact", "Occupation", "Gender", "MaritalStatus",
                        "Designation", "ProductPitched"]

X_train, y_train = train_df[numeric_features + categorical_features], train_df[TARGET]
X_test, y_test = test_df[numeric_features + categorical_features], test_df[TARGET]

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)} | scale_pos_weight = {scale_pos_weight:.2f}")

# ------------------------------------------------------------------ preprocessing
preprocessor = make_column_transformer(
    (Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_features),
    (Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
               ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
)

# ------------------------------------------------------------------ models + grids
candidates = {
    "DecisionTree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [5, 10, 20]},
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1),
        {"model__n_estimators": [100, 200], "model__max_depth": [8, 12, None],
         "model__min_samples_leaf": [1, 3]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1],
         "model__max_depth": [3, 4], "model__subsample": [0.8]},
    ),
    "XGBoost": (
        XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=RANDOM_STATE,
                      eval_metric="logloss", n_jobs=-1),
        {"model__n_estimators": [100, 200], "model__max_depth": [4, 6],
         "model__learning_rate": [0.05, 0.1], "model__colsample_bytree": [0.6, 0.8]},
    ),
}

# ------------------------------------------------------------------ MLflow
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
try:
    requests.get(tracking_uri, timeout=3)
except Exception:
    print("MLflow server not reachable, falling back to a local file store.")
    tracking_uri = "file:./mlruns"
mlflow.set_tracking_uri(tracking_uri)
mlflow.set_experiment("tourism-wellness-package")
print("MLflow tracking URI:", tracking_uri)


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
        "roc_auc": roc_auc_score(y, proba),
    }


os.makedirs(MODEL_DIR, exist_ok=True)
results, fitted = [], {}
for name, (clf, grid) in candidates.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    with mlflow.start_run(run_name=name):
        search = GridSearchCV(pipe, grid, cv=3, scoring="f1", n_jobs=-1)
        search.fit(X_train, y_train)

        # one nested run per hyper-parameter combination
        cv = search.cv_results_
        for i, params in enumerate(cv["params"]):
            with mlflow.start_run(run_name=f"{name}_cfg{i}", nested=True):
                mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                mlflow.log_metric("cv_mean_f1", cv["mean_test_score"][i])
                mlflow.log_metric("cv_std_f1", cv["std_test_score"][i])

        best = search.best_estimator_
        tr, te = evaluate(best, X_train, y_train), evaluate(best, X_test, y_test)
        mlflow.log_params({k.replace("model__", "best_"): v for k, v in search.best_params_.items()})
        mlflow.log_param("threshold", THRESHOLD)
        mlflow.log_metric("cv_best_f1", search.best_score_)
        mlflow.log_metrics({f"train_{k}": v for k, v in tr.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in te.items()})

    fitted[name] = (best, search.best_score_, search.best_params_)
    results.append({"model": name, "cv_f1": search.best_score_,
                    **{f"train_{k}": v for k, v in tr.items()},
                    **{f"test_{k}": v for k, v in te.items()}})
    print(f"{name:17s} cv_f1={search.best_score_:.3f} | test recall={te['recall']:.3f} "
          f"f1={te['f1']:.3f} auc={te['roc_auc']:.3f}")

results_df = pd.DataFrame(results).sort_values("cv_f1", ascending=False)
results_df.to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)
print("\nModel comparison:")
print(results_df.round(3).to_string(index=False))

# ------------------------------------------------------------------ pick + register best model
best_name = results_df.iloc[0]["model"]
best_model, best_cv, best_params = fitted[best_name]
print(f"\nBest model (highest cross-validated F1): {best_name}")

y_pred = (best_model.predict_proba(X_test)[:, 1] >= THRESHOLD).astype(int)
print(classification_report(y_test, y_pred, target_names=["No purchase", "Purchase"]))

with mlflow.start_run(run_name=f"best_model_{best_name}"):
    mlflow.log_param("model_family", best_name)
    mlflow.log_params({k.replace("model__", "best_"): v for k, v in best_params.items()})
    mlflow.log_param("threshold", THRESHOLD)
    mlflow.log_metrics({f"test_{k}": v for k, v in evaluate(best_model, X_test, y_test).items()})
    mlflow.sklearn.log_model(best_model, artifact_path="model", serialization_format="cloudpickle")

model_path = os.path.join(MODEL_DIR, MODEL_FILE)
joblib.dump(best_model, model_path)

# metadata consumed by the Streamlit app (input options and numeric ranges)
full = pd.concat([X_train, X_test])
metadata = {
    "threshold": THRESHOLD,
    "model_family": best_name,
    "categorical": {c: sorted(full[c].dropna().unique().tolist()) for c in categorical_features},
    "numeric": {c: {"min": float(full[c].min()), "max": float(full[c].max()),
                    "median": float(full[c].median()),
                    "is_int": bool((full[c].dropna() % 1 == 0).all())} for c in numeric_features},
}
metadata_path = os.path.join(MODEL_DIR, METADATA_FILE)
with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=2)

if api is not None:
    api.create_repo(repo_id=MODEL_REPO, repo_type="model", private=False, exist_ok=True)
    for local, remote in [(model_path, MODEL_FILE), (metadata_path, METADATA_FILE)]:
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=MODEL_REPO, repo_type="model")
    print(f"Registered model at https://huggingface.co/{MODEL_REPO}")
else:
    print("HF_TOKEN not set - model saved locally, skipping upload to the Hugging Face Hub.")
