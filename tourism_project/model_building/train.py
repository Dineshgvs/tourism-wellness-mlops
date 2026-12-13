"""Model building with experiment tracking in MLflow.

Each candidate model is tuned with 5-fold stratified grid search on the training split and every
search is logged to MLflow. The winner is chosen by cross-validated F1 on the training data (the test
set is never used for selection), then evaluated once on the held-out test set and saved.
"""
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_DIR = "tourism_project/data"
MODEL_DIR = "tourism_project/model_building"
TARGET = "ProdTaken"
CATEGORICAL = ["TypeofContact", "Occupation", "Gender", "ProductPitched", "MaritalStatus", "Designation"]
RANDOM_STATE = 42
CV_FOLDS = 5
EXPERIMENT_NAME = "tourism-wellness-package"
MODEL_FILE = "best_model.joblib"

HF_USERNAME = os.environ.get("HF_USERNAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN")
DATASET_REPO = f"{HF_USERNAME}/tourism-wellness-dataset"
MODEL_REPO = f"{HF_USERNAME}/tourism-wellness-model"

CANDIDATES = {
    "LogisticRegression": (
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        {"clf__C": [0.1, 1.0, 10.0]},
    ),
    "DecisionTree": (
        DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
        {"clf__max_depth": [3, 5, 8, None], "clf__min_samples_leaf": [1, 5, 10]},
    ),
    "Bagging": (
        BaggingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [50, 100], "clf__max_samples": [0.7, 1.0]},
    ),
    "RandomForest": (
        RandomForestClassifier(class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1),
        {"clf__n_estimators": [100, 200], "clf__max_depth": [None, 10], "clf__min_samples_leaf": [1, 3]},
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [50, 100], "clf__learning_rate": [0.5, 1.0]},
    ),
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 4]},
    ),
}


def load_split(name: str) -> pd.DataFrame:
    """Use the local split if present (notebook / same runner), otherwise download it from the Hub."""
    local_path = os.path.join(DATA_DIR, f"{name}.csv")
    if os.path.exists(local_path):
        return pd.read_csv(local_path)
    if not (HF_TOKEN and HF_USERNAME):
        raise FileNotFoundError(f"{local_path} not found and no Hugging Face credentials to download it.")
    path = hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset", filename=f"processed/{name}.csv", token=HF_TOKEN
    )
    return pd.read_csv(path)


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train = load_split("train")
    test = load_split("test")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]
    numeric_cols = [c for c in X_train.columns if c not in CATEGORICAL]

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), numeric_cols),
    ])
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    mlflow.set_experiment(EXPERIMENT_NAME)

    rows, fitted = [], {}
    for name, (estimator, grid) in CANDIDATES.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", estimator)])
        search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1, refit=True)
        with mlflow.start_run(run_name=name):
            search.fit(X_train, y_train)
            best = search.best_estimator_
            test_metrics = evaluate(best, X_test, y_test)

            mlflow.log_param("model_family", name)
            mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_param("cv_folds", CV_FOLDS)
            mlflow.log_metric("cv_f1", search.best_score_)
            mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
            mlflow.sklearn.log_model(best, artifact_path="model")

        fitted[name] = best
        rows.append({"model": name, "cv_f1": search.best_score_, **test_metrics})
        print(f"{name:18s} cv_f1={search.best_score_:.3f} test_f1={test_metrics['f1']:.3f} "
              f"test_roc_auc={test_metrics['roc_auc']:.3f}")

    comparison = pd.DataFrame(rows).sort_values("cv_f1", ascending=False).reset_index(drop=True)
    comparison.round(4).to_csv(os.path.join(MODEL_DIR, "model_comparison.csv"), index=False)

    best_name = comparison.loc[0, "model"]
    best_model = fitted[best_name]
    best_metrics = comparison.loc[0].drop(["model", "cv_f1"]).to_dict()
    joblib.dump(best_model, os.path.join(MODEL_DIR, MODEL_FILE))

    with mlflow.start_run(run_name="best-model-selection"):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_metrics({f"test_{k}": v for k, v in best_metrics.items()})
        mlflow.log_artifact(os.path.join(MODEL_DIR, "model_comparison.csv"))

    print("\nModel comparison (sorted by CV F1):")
    print(comparison.round(4).to_string(index=False))
    print(f"\nSelected model: {best_name}")
    print(f"Saved to {os.path.join(MODEL_DIR, MODEL_FILE)}")

    if HF_TOKEN and HF_USERNAME:
        api = HfApi(token=HF_TOKEN)
        api.create_repo(repo_id=MODEL_REPO, repo_type="model", exist_ok=True)
        for fname in [MODEL_FILE, "model_comparison.csv"]:
            api.upload_file(
                path_or_fileobj=os.path.join(MODEL_DIR, fname),
                path_in_repo=fname,
                repo_id=MODEL_REPO,
                repo_type="model",
                commit_message=f"Register {best_name} model",
            )
        print(f"Model registered at https://huggingface.co/{MODEL_REPO}")
    else:
        print("HF_TOKEN / HF_USERNAME not set - skipping model upload to the Hugging Face Hub.")


if __name__ == "__main__":
    main()
