"""Model evaluation and cross-validation utilities."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_validate

from config import CV_FOLDS, PLOTS_DIR, SEED

DEFAULT_SCORING = {
    "accuracy": "accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
}


def run_cross_validation(
    estimator,
    X,
    y,
    n_splits: int = CV_FOLDS,
    scoring=None,
    return_train_score: bool = True,
    random_state: int = SEED,
    title: str | None = None,
):
    """Run StratifiedKFold cross_validate and print summary metrics."""
    if title:
        print("\n" + "=" * 50)
        print(title)
        print("=" * 50)

    scoring = scoring or DEFAULT_SCORING
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    cv_results = cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scoring,
        return_train_score=return_train_score,
        n_jobs=-1,
    )

    for metric in scoring:
        val_scores = cv_results[f"test_{metric}"]
        print(f"\n{metric.upper()}")
        if return_train_score:
            train_scores = cv_results[f"train_{metric}"]
            print(f"Train Mean: {train_scores.mean():.4f}")
            print(f"Validation Mean: {val_scores.mean():.4f}")
            print(f"Train Std: {train_scores.std():.4f}")
            print(f"Validation Std: {val_scores.std():.4f}")
            print(f"Gap: {train_scores.mean() - val_scores.mean():.4f}")
        else:
            print(f"Validation Mean: {val_scores.mean():.4f}")
            print(f"Validation Std: {val_scores.std():.4f}")

    return cv_results


def evaluate_model(
    model,
    X,
    y,
    model_type: str = "sklearn",
    plot: bool = False,
    plot_name: str | None = None,
) -> float:
    """Compute ROC-AUC (and optionally save/show ROC curve) for sklearn or PyTorch models."""
    if model_type == "sklearn":
        y_pred_proba = model.predict_proba(X)[:, 1]
    else:
        model.eval()
        with torch.no_grad():
            X_tensor = torch.as_tensor(X, dtype=torch.float32)
            logits = model(X_tensor).squeeze(-1)
            y_pred_proba = torch.sigmoid(logits).cpu().numpy()

    auc_score = roc_auc_score(y, y_pred_proba)
    print(f"ROC-AUC Score: {auc_score:.4f}")

    if plot or plot_name:
        fpr, tpr, _ = roc_curve(y, y_pred_proba)
        fig, ax = plt.subplots(figsize=(6.5, 5))
        ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc_score:.3f}")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curve - {plot_name}" if plot_name else "ROC Curve")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        plt.tight_layout()

        if plot_name:
            os.makedirs(PLOTS_DIR, exist_ok=True)
            safe_name = plot_name.lower().replace(" ", "_").replace("+", "_")
            path = os.path.join(PLOTS_DIR, f"{safe_name}_roc_curve.png")
            plt.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved plot -> {path}")

        if plot:
            plt.show()
        else:
            plt.close(fig)

    return auc_score
