"""Utilities for saving models, experiment results, and generating plots."""

import json
import os
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from config import MODELS_DIR, PLOTS_DIR, RESULTS_DIR


def ensure_output_dirs() -> None:
    """Create output directories for models, results, and plots if missing."""
    for directory in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR):
        os.makedirs(directory, exist_ok=True)


def get_model_path(name: str, model_type: str = "sklearn") -> str:
    """Return the expected file path for a saved model."""
    safe_name = name.lower().replace(" ", "_").replace("+", "_")
    ext = "pt" if model_type == "pytorch" else "joblib"
    return os.path.join(MODELS_DIR, f"{safe_name}.{ext}")


def model_exists(name: str, model_type: str = "sklearn") -> bool:
    """Check whether a saved model file already exists."""
    return os.path.isfile(get_model_path(name, model_type=model_type))


def save_model(model, name: str, model_type: str = "sklearn") -> str:
    """Save a fitted sklearn/XGBoost pipeline or PyTorch model to MODELS_DIR."""
    ensure_output_dirs()
    path = get_model_path(name, model_type=model_type)
    if model_type == "pytorch":
        torch.save(model.state_dict(), path)
    else:
        joblib.dump(model, path)
    print(f"Saved model -> {path}")
    return path


def load_model(name: str, model_type: str = "sklearn", pytorch_model_fn=None):
    """Load a saved sklearn/XGBoost pipeline or PyTorch model from MODELS_DIR."""
    path = get_model_path(name, model_type=model_type)
    print(f"Loading saved model <- {path}")
    if model_type == "pytorch":
        if pytorch_model_fn is None:
            raise ValueError("pytorch_model_fn must be provided when loading a PyTorch model.")
        model = pytorch_model_fn()
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    return joblib.load(path)


def evaluate_loaded_sklearn_model(model, X, y, experiment_name: str) -> dict:
    """Evaluate a loaded sklearn/XGBoost model on (X, y) without re-training."""
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    acc = float(accuracy_score(y, y_pred))
    f1 = float(f1_score(y, y_pred))
    auc = float(roc_auc_score(y, y_proba))

    print(f"[Loaded: {experiment_name}] ROC-AUC: {auc:.4f} | F1: {f1:.4f} | Accuracy: {acc:.4f}")
    return {
        "experiment": experiment_name,
        "val_roc_auc_mean": round(auc, 4),
        "val_f1_mean": round(f1, 4),
        "val_accuracy_mean": round(acc, 4),
        "source": "loaded",
    }


def load_saved_results(base_name: str = "experiment_results") -> list[dict]:
    """Load previously saved experiment records from CSV (with JSON fallback)."""
    csv_path = os.path.join(RESULTS_DIR, f"{base_name}.csv")
    if os.path.isfile(csv_path):
        df = pd.read_csv(csv_path)
        records = []
        for row in df.to_dict(orient="records"):
            clean_row = {k: v for k, v in row.items() if pd.notna(v)}
            records.append(clean_row)
        return records

    json_path = os.path.join(RESULTS_DIR, f"{base_name}.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def get_saved_result(experiment_name: str, base_name: str = "experiment_results") -> dict | None:
    """Look up a single experiment's saved result record by name."""
    for rec in load_saved_results(base_name=base_name):
        if rec.get("experiment") == experiment_name:
            out = dict(rec)
            out["source"] = "loaded_results"
            return out
    return None


def save_results(records: list[dict], base_name: str = "experiment_results") -> tuple[str, str]:
    """Save experiment summary records to CSV and JSON (synced, without NaNs) in RESULTS_DIR."""
    ensure_output_dirs()
    csv_path = os.path.join(RESULTS_DIR, f"{base_name}.csv")
    json_path = os.path.join(RESULTS_DIR, f"{base_name}.json")

    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)

    clean_records = [
        {k: v for k, v in row.items() if pd.notna(v)}
        for row in df.to_dict(orient="records")
    ]
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(clean_records, f, indent=2)

    print(f"Saved results CSV -> {csv_path}")
    print(f"Saved results JSON -> {json_path}")
    return csv_path, json_path


def extract_cv_record(experiment_name: str, cv_results: dict, has_train: bool = True) -> dict:
    """Extract mean/std summary metrics from sklearn cross_validate output."""
    record = {"experiment": experiment_name}
    for metric in ("roc_auc", "f1", "accuracy"):
        val_key = f"test_{metric}"
        if val_key in cv_results:
            val_mean = float(np.mean(cv_results[val_key]))
            val_std = float(np.std(cv_results[val_key]))
            record[f"val_{metric}_mean"] = round(val_mean, 4)
            record[f"val_{metric}_std"] = round(val_std, 4)

            if has_train and f"train_{metric}" in cv_results:
                train_mean = float(np.mean(cv_results[f"train_{metric}"]))
                record[f"train_{metric}_mean"] = round(train_mean, 4)
                record[f"{metric}_gap"] = round(train_mean - val_mean, 4)
    return record


def plot_nn_history(history: dict, name: str = "b2b_neuron") -> str:
    """Plot training and validation loss & accuracy curves for a PyTorch model."""
    ensure_output_dirs()
    epochs = history["epoch"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title(f"{name} - Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", linewidth=2)
    axes[1].set_title(f"{name} - Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, f"{name}_learning_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {path}")
    return path


def plot_decision_tree_experiments(dt_records: list[dict]) -> str:
    """Plot Train vs Validation ROC-AUC and F1 across Decision Tree configurations."""
    ensure_output_dirs()
    labels = [r["experiment"].replace("DecisionTree ", "") for r in dt_records]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x, [r["train_roc_auc_mean"] for r in dt_records], marker="o", label="Train ROC-AUC")
    ax.plot(x, [r["val_roc_auc_mean"] for r in dt_records], marker="o", label="Val ROC-AUC")
    ax.plot(x, [r["val_f1_mean"] for r in dt_records], marker="s", linestyle="--", label="Val F1")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Decision Tree Hyperparameter Sweep (Train vs Validation)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "decision_tree_sweep.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {path}")
    return path


def plot_feature_importance(
    pipeline,
    title: str,
    filename: str,
    top_n: int = 20,
    feature_names: list[str] | None = None,
) -> str | None:
    """Plot top-N feature importances (tree models) or |coefficients| (linear models)."""
    ensure_output_dirs()
    clf = pipeline.named_steps.get("classifier", pipeline)

    if hasattr(clf, "feature_importances_"):
        importances = np.asarray(clf.feature_importances_)
        xlabel = "Feature Importance"
    elif hasattr(clf, "coef_"):
        importances = np.abs(np.asarray(clf.coef_).ravel())
        xlabel = "|Coefficient|"
    else:
        return None

    n_features = len(importances)
    if feature_names is None or len(feature_names) != n_features:
        feature_names = [f"feature_{i + 1}" for i in range(n_features)]

    top_k = min(top_n, n_features)
    idx = np.argsort(importances)[-top_k:]

    fig, ax = plt.subplots(figsize=(9, max(4, top_k * 0.28)))
    ax.barh(range(top_k), importances[idx], color="#2b6cb0")
    ax.set_yticks(range(top_k))
    ax.set_yticklabels([feature_names[i] for i in idx], fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {path}")
    return path


def plot_model_comparison(records: list[dict]) -> str | None:
    """Plot grouped comparison of Validation ROC-AUC, F1, and Accuracy across experiments."""
    if not records:
        return None
    ensure_output_dirs()

    df = pd.DataFrame(records)
    if "val_roc_auc_mean" not in df.columns:
        return None

    df_sorted = df.sort_values(by="val_roc_auc_mean", ascending=True)
    y_pos = np.arange(len(df_sorted))
    height = 0.26

    fig, ax = plt.subplots(figsize=(11, max(5, len(df_sorted) * 0.55)))

    auc_vals = df_sorted["val_roc_auc_mean"].fillna(0).values
    f1_vals = df_sorted.get("val_f1_mean", pd.Series(0, index=df_sorted.index)).fillna(0).values
    acc_vals = df_sorted.get("val_accuracy_mean", pd.Series(0, index=df_sorted.index)).fillna(0).values

    bars_auc = ax.barh(y_pos + height, auc_vals, height, label="Val ROC-AUC", color="#2b6cb0")
    bars_f1 = ax.barh(y_pos, f1_vals, height, label="Val F1", color="#38a169")
    bars_acc = ax.barh(y_pos - height, acc_vals, height, label="Val Accuracy", color="#dd6b20")

    for bars in (bars_auc, bars_f1, bars_acc):
        for bar in bars:
            w = bar.get_width()
            if w > 0:
                ax.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_sorted["experiment"], fontsize=9)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("Validation Score")
    ax.set_title("Experiments Comparison (Sorted by Validation ROC-AUC)")
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend(loc="lower right")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot -> {path}")
    return path


def plot_metrics_summary_from_csv(csv_path: str | None = None) -> list[str]:
    """Read experiment_results.csv directly and generate comparison and ranking plots."""
    ensure_output_dirs()
    if csv_path is None:
        csv_path = os.path.join(RESULTS_DIR, "experiment_results.csv")
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    records = [
        {k: v for k, v in row.items() if pd.notna(v)}
        for row in df.to_dict(orient="records")
    ]
    saved_paths = []

    comp_path = plot_model_comparison(records)
    if comp_path:
        saved_paths.append(comp_path)

    # Individual metric bar charts from CSV
    df_sorted = df.sort_values(by="val_roc_auc_mean", ascending=True)
    for col, title, color, fname in (
        ("val_roc_auc_mean", "Validation ROC-AUC by Model", "#2b6cb0", "roc_auc_comparison.png"),
        ("val_f1_mean", "Validation F1 Score by Model", "#38a169", "f1_comparison.png"),
        ("val_accuracy_mean", "Validation Accuracy by Model", "#dd6b20", "accuracy_comparison.png"),
    ):
        if col not in df_sorted.columns:
            continue
        fig, ax = plt.subplots(figsize=(9.5, max(4, len(df_sorted) * 0.5)))
        vals = df_sorted[col].fillna(0).values
        bars = ax.barh(df_sorted["experiment"], vals, color=color, height=0.55)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.grid(True, axis="x", alpha=0.3)
        plt.tight_layout()
        out_path = os.path.join(PLOTS_DIR, fname)
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved plot -> {out_path}")
        saved_paths.append(out_path)

    return saved_paths
