"""Unified experiment runners for all models in the pipeline."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
import torch
from xgboost import XGBClassifier

from config import (
    B2B_NEURON_PARAMS,
    CAPPING_LOWER,
    CAPPING_UPPER,
    DECISION_TREE_EXPERIMENTS,
    IMPUTE_STRATEGY,
    LR_CV_FOLDS,
    PCA_N_COMPONENTS,
    RANDOM_FOREST_PARAMS,
    SEED,
    SUBMISSION_PATH,
    XGBOOST_PARAMS,
)
from src.evaluation import evaluate_model, run_cross_validation
from src.models.neural_nets import B2BNeuron, apply_autoencoder, train_b2b_neuron
from src.preprocessing import (
    Capping,
    apply_sfs,
    apply_zscoring,
    build_sklearn_pipeline,
    capping,
    handle_missing_values,
)
from src.reporting import (
    evaluate_loaded_sklearn_model,
    extract_cv_record,
    get_saved_result,
    load_model,
    load_saved_results,
    model_exists,
    plot_decision_tree_experiments,
    plot_feature_importance,
    plot_nn_history,
    save_model,
)


def _get_record_for_loaded_model(model, X_train, y_train, experiment_name: str) -> dict:
    """Return saved CV metrics from results JSON if available, else evaluate on X_train."""
    saved_rec = get_saved_result(experiment_name)
    if saved_rec is not None:
        print(
            f"[Results Loaded: {experiment_name}] "
            f"Val ROC-AUC: {saved_rec.get('val_roc_auc_mean', 'N/A')} | "
            f"Val F1: {saved_rec.get('val_f1_mean', 'N/A')} | "
            f"Val Accuracy: {saved_rec.get('val_accuracy_mean', 'N/A')}"
        )
        return saved_rec
    return evaluate_loaded_sklearn_model(model, X_train, y_train, experiment_name)


def run_dummy_baseline(X_train, y_train, force_retrain: bool = False) -> dict:
    """Evaluate DummyClassifier (most_frequent) baseline via CV or load saved model."""
    model_name = "dummy_baseline"
    if not force_retrain and model_exists(model_name):
        dummy = load_model(model_name)
        return _get_record_for_loaded_model(dummy, X_train, y_train, "DummyClassifier")

    dummy = DummyClassifier(strategy="most_frequent")
    cv_results = run_cross_validation(
        dummy,
        X_train,
        y_train,
        return_train_score=False,
        title="BASELINE: DUMMY CLASSIFIER",
    )
    dummy.fit(X_train, y_train)
    save_model(dummy, model_name)
    record = extract_cv_record("DummyClassifier", cv_results, has_train=False)
    record["source"] = "trained"
    return record


def _train_or_load_pipeline(
    pipeline: Pipeline,
    X_train,
    y_train,
    title: str,
    model_name: str,
    n_splits: int = LR_CV_FOLDS,
    plot_importance: bool = False,
    force_retrain: bool = False,
) -> dict:
    """Load saved pipeline if available, otherwise run CV, fit, save, and plot."""
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

    if not force_retrain and model_exists(model_name):
        loaded = load_model(model_name)
        expected_features = getattr(loaded, "n_features_in_", X_train.shape[1])
        if expected_features == X_train.shape[1]:
            record = _get_record_for_loaded_model(loaded, X_train, y_train, model_name)
            evaluate_model(loaded, X_train, y_train, model_type="sklearn", plot_name=model_name)
            if plot_importance:
                plot_feature_importance(
                    loaded,
                    title=f"{model_name} - Top 20 |Coefficients|",
                    filename=f"{model_name}_feature_importance.png",
                )
            return record
        print(
            f"Saved model '{model_name}' expects {expected_features} features, "
            f"but input has {X_train.shape[1]}. Retraining..."
        )

    cv_results = run_cross_validation(
        pipeline,
        X_train,
        y_train,
        n_splits=n_splits,
        return_train_score=True,
    )

    pipeline.fit(X_train, y_train)
    fitted_clf = pipeline.named_steps.get("classifier")
    if fitted_clf is not None and getattr(fitted_clf, "penalty", None) == "l1":
        print(f"Number of Zeros Coef_ : {np.sum(fitted_clf.coef_ == 0)}")

    evaluate_model(pipeline, X_train, y_train, model_type="sklearn", plot_name=model_name)
    save_model(pipeline, model_name)
    if plot_importance:
        plot_feature_importance(
            pipeline,
            title=f"{model_name} - Top 20 |Coefficients|",
            filename=f"{model_name}_feature_importance.png",
        )

    record = extract_cv_record(model_name, cv_results, has_train=True)
    record["source"] = "trained"
    return record


def run_logistic_regression_experiments(
    X_train,
    y_train,
    X_test,
    include_sfs: bool = False,
    include_autoencoder: bool = False,
    force_retrain: bool = False,
) -> list[dict]:
    """Run Logistic Regression experiments (L1, PCA, and optionally SFS / AutoEncoder)."""
    records = []

    # Experiment 1: Logistic Regression (L1)
    lr_l1 = build_sklearn_pipeline(
        LogisticRegression(penalty="l1", solver="liblinear", C=1.0, max_iter=1000, random_state=SEED),
        use_scaler=True,
    )
    records.append(
        _train_or_load_pipeline(
            lr_l1,
            X_train,
            y_train,
            title="EXPERIMENT 1: LOGISTIC REGRESSION (L1)",
            model_name="LogisticRegression_L1",
            plot_importance=True,
            force_retrain=force_retrain,
        )
    )

    # Experiment 2: Logistic Regression + PCA (PCA inside Pipeline so loaded model works on raw X)
    lr_pca = Pipeline(
        [
            ("imputer", SimpleImputer(strategy=IMPUTE_STRATEGY)),
            ("capping", Capping(lower=CAPPING_LOWER, upper=CAPPING_UPPER)),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=PCA_N_COMPONENTS, random_state=SEED)),
            ("classifier", LogisticRegression(penalty="l2", solver="liblinear", C=1.0, max_iter=1000, random_state=SEED)),
        ]
    )
    records.append(
        _train_or_load_pipeline(
            lr_pca,
            X_train,
            y_train,
            title="EXPERIMENT 2: LOGISTIC REGRESSION + PCA",
            model_name="LogisticRegression_PCA",
            force_retrain=force_retrain,
        )
    )

    if include_sfs or include_autoencoder:
        X_tr_clean, X_te_clean = handle_missing_values(X_train, X_test, strategy="median")
        X_tr_cap, X_te_cap = capping(X_tr_clean, X_te_clean)
        X_tr_scaled, X_te_scaled = apply_zscoring(X_tr_cap, X_te_cap)

        if include_sfs:
            X_tr_sfs, _ = apply_sfs(X_tr_clean, y_train, X_te_clean)
            lr_sfs = build_sklearn_pipeline(
                LogisticRegression(penalty="l2", solver="liblinear", C=1.0, max_iter=1000, random_state=SEED),
                use_scaler=True,
            )
            records.append(
                _train_or_load_pipeline(
                    lr_sfs,
                    X_tr_sfs,
                    y_train,
                    title="EXPERIMENT 3: LOGISTIC REGRESSION + SFS",
                    model_name="LogisticRegression_SFS",
                    force_retrain=force_retrain,
                )
            )

        if include_autoencoder:
            X_tr_latent, _, ae_loss = apply_autoencoder(X_tr_scaled, X_te_scaled)
            print(f"Loss After AutoEncoder = {ae_loss:.6f}")
            lr_ae = build_sklearn_pipeline(
                LogisticRegression(penalty="l2", solver="liblinear", C=1.0, max_iter=1000, random_state=SEED),
                use_scaler=True,
            )
            records.append(
                _train_or_load_pipeline(
                    lr_ae,
                    X_tr_latent,
                    y_train,
                    title="EXPERIMENT 4: LOGISTIC REGRESSION + AUTOENCODER",
                    model_name="LogisticRegression_AutoEncoder",
                    force_retrain=force_retrain,
                )
            )

    return records


def run_decision_tree_experiments(X_train, y_train, force_retrain: bool = False) -> list[dict]:
    """Load best saved DecisionTree if available, otherwise run sweep and save best."""
    best_model_name = "decision_tree_best"
    if not force_retrain and model_exists(best_model_name):
        print("\n" + "=" * 50)
        print("DECISION TREE (LOADING SAVED BEST MODEL)")
        print("=" * 50)
        best_model = load_model(best_model_name)
        evaluate_model(best_model, X_train, y_train, model_type="sklearn", plot_name=best_model_name)

        saved_dt_records = [
            dict(r, source="loaded_results")
            for r in load_saved_results()
            if r.get("experiment", "").startswith("DecisionTree (")
        ]
        if saved_dt_records:
            plot_decision_tree_experiments(saved_dt_records)
            return saved_dt_records

        record = _get_record_for_loaded_model(best_model, X_train, y_train, "DecisionTree_Best")
        return [record]

    dt_records = []
    best_record = None
    best_params = None

    for idx, params in enumerate(DECISION_TREE_EXPERIMENTS, 1):
        estimator = build_sklearn_pipeline(
            DecisionTreeClassifier(criterion="gini", random_state=SEED, **params),
            use_scaler=False,
        )
        cv_results = run_cross_validation(
            estimator,
            X_train,
            y_train,
            title=f"DECISION TREE EXPERIMENT {idx}: {params}",
        )
        label = f"DecisionTree (d={params['max_depth']}, leaf={params['min_samples_leaf']})"
        rec = extract_cv_record(label, cv_results, has_train=True)
        rec["source"] = "trained"
        dt_records.append(rec)

        if best_record is None or rec["val_roc_auc_mean"] > best_record["val_roc_auc_mean"]:
            best_record = rec
            best_params = params

    if best_params is not None:
        best_estimator = build_sklearn_pipeline(
            DecisionTreeClassifier(criterion="gini", random_state=SEED, **best_params),
            use_scaler=False,
        )
        best_estimator.fit(X_train, y_train)
        save_model(best_estimator, best_model_name)
        evaluate_model(best_estimator, X_train, y_train, model_type="sklearn", plot_name=best_model_name)

    plot_decision_tree_experiments(dt_records)
    return dt_records


def run_random_forest_experiment(X_train, y_train, force_retrain: bool = False) -> dict:
    """Load saved RandomForest if available, otherwise train via CV and save."""
    model_name = "random_forest"
    if not force_retrain and model_exists(model_name):
        print("\n" + "=" * 50)
        print("RANDOM FOREST (LOADING SAVED MODEL)")
        print("=" * 50)
        estimator = load_model(model_name)
        record = _get_record_for_loaded_model(estimator, X_train, y_train, "RandomForest")
        evaluate_model(estimator, X_train, y_train, model_type="sklearn", plot_name=model_name)
        plot_feature_importance(
            estimator,
            title="Random Forest - Top 20 Feature Importances",
            filename="random_forest_feature_importance.png",
        )
        return record

    estimator = build_sklearn_pipeline(
        RandomForestClassifier(**RANDOM_FOREST_PARAMS),
        use_scaler=False,
    )
    cv_results = run_cross_validation(
        estimator,
        X_train,
        y_train,
        title="RANDOM FOREST EXPERIMENT",
    )
    estimator.fit(X_train, y_train)
    save_model(estimator, model_name)
    evaluate_model(estimator, X_train, y_train, model_type="sklearn", plot_name=model_name)
    plot_feature_importance(
        estimator,
        title="Random Forest - Top 20 Feature Importances",
        filename="random_forest_feature_importance.png",
    )
    record = extract_cv_record("RandomForest", cv_results, has_train=True)
    record["source"] = "trained"
    return record


def run_neural_network_experiment(X_train, y_train, force_retrain: bool = False) -> dict:
    """Load saved B2BNeuron if available, otherwise train on stratified split and save."""
    print("\n" + "=" * 50)
    print("NEURAL NETWORK EXPERIMENT (B2BNeuron)")
    print("=" * 50)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train
    )
    X_tr, X_val = handle_missing_values(X_tr, X_val, strategy="median")
    X_tr, X_val = capping(X_tr, X_val)
    X_tr, X_val = apply_zscoring(X_tr, X_val)

    model_name = "b2b_neuron"
    if not force_retrain and model_exists(model_name, model_type="pytorch"):
        model = load_model(
            model_name,
            model_type="pytorch",
            pytorch_model_fn=lambda: B2BNeuron(
                input_dim=X_val.shape[1],
                hidden1=B2B_NEURON_PARAMS["hidden1"],
                hidden2=B2B_NEURON_PARAMS["hidden2"],
                hidden3=B2B_NEURON_PARAMS["hidden3"],
                hidden4=B2B_NEURON_PARAMS["hidden4"],
                hidden5=B2B_NEURON_PARAMS["hidden5"],
            ),
        )
        with torch.no_grad():
            X_val_t = torch.as_tensor(X_val, dtype=torch.float32)
            val_probs = torch.sigmoid(model(X_val_t)).squeeze(1).cpu().numpy()
            val_preds = (val_probs > 0.5).astype(int)
            val_auc = float(roc_auc_score(y_val, val_probs))
            val_f1 = float(f1_score(y_val, val_preds))
            val_acc = float(accuracy_score(y_val, val_preds))

        print(f"[Loaded: B2BNeuron_MLP] ROC-AUC: {val_auc:.4f} | F1: {val_f1:.4f} | Accuracy: {val_acc:.4f}")
        evaluate_model(model, X_val, y_val, model_type="pytorch", plot_name="b2b_neuron_val")

        saved_rec = get_saved_result("B2BNeuron_MLP")
        if saved_rec is not None:
            print(
                f"[Results Loaded: B2BNeuron_MLP] "
                f"Val ROC-AUC: {saved_rec.get('val_roc_auc_mean', 'N/A')} | "
                f"Val F1: {saved_rec.get('val_f1_mean', 'N/A')} | "
                f"Val Accuracy: {saved_rec.get('val_accuracy_mean', 'N/A')}"
            )
            return saved_rec

        return {
            "experiment": "B2BNeuron_MLP",
            "val_roc_auc_mean": round(val_auc, 4),
            "val_f1_mean": round(val_f1, 4),
            "val_accuracy_mean": round(val_acc, 4),
            "source": "loaded",
        }

    model, history, metrics = train_b2b_neuron(
        X_tr,
        y_tr,
        X_val,
        y_val,
        lr=B2B_NEURON_PARAMS["lr"],
        epochs=B2B_NEURON_PARAMS["epochs"],
    )
    print(
        f"Final -> train_loss: {metrics['train_loss']:.6f} | val_loss: {metrics['val_loss']:.6f} | "
        f"train_acc: {metrics['train_acc']:.4f} | val_acc: {metrics['val_acc']:.4f} | "
        f"val_roc_auc: {metrics['val_roc_auc']:.4f}"
    )

    save_model(model, model_name, model_type="pytorch")
    plot_nn_history(history, name="b2b_neuron")
    evaluate_model(model, X_val, y_val, model_type="pytorch", plot_name="b2b_neuron_val")

    return {
        "experiment": "B2BNeuron_MLP",
        "val_roc_auc_mean": round(metrics["val_roc_auc"], 4),
        "val_f1_mean": round(metrics["val_f1"], 4),
        "val_accuracy_mean": round(metrics["val_acc"], 4),
        "train_accuracy_mean": round(metrics["train_acc"], 4),
        "accuracy_gap": round(metrics["train_acc"] - metrics["val_acc"], 4),
        "source": "trained",
    }


def run_xgboost_experiment(
    X_train,
    y_train,
    X_test=None,
    test_ids=None,
    save_submission: bool = False,
    submission_path: str = SUBMISSION_PATH,
    force_retrain: bool = False,
) -> dict:
    """Load saved XGBoost if available, otherwise run CV, fit, save, and optionally submit."""
    model_name = "xgboost_final"
    if not force_retrain and model_exists(model_name):
        print("\n" + "=" * 50)
        print("FINAL MODEL: XGBOOST (LOADING SAVED MODEL)")
        print("=" * 50)
        pipeline = load_model(model_name)
        record = _get_record_for_loaded_model(pipeline, X_train, y_train, "XGBoost")
    else:
        pipeline = build_sklearn_pipeline(
            XGBClassifier(**XGBOOST_PARAMS),
            use_scaler=False,
        )
        cv_results = run_cross_validation(
            pipeline,
            X_train,
            y_train,
            title="FINAL MODEL: XGBOOST",
        )
        print("\nFitting XGBoost on full training data...")
        pipeline.fit(X_train, y_train)
        save_model(pipeline, model_name)
        record = extract_cv_record("XGBoost", cv_results, has_train=True)
        record["source"] = "trained"

    evaluate_model(pipeline, X_train, y_train, model_type="sklearn", plot_name=model_name)
    plot_feature_importance(
        pipeline,
        title="XGBoost - Top 20 Feature Importances",
        filename="xgboost_feature_importance.png",
    )

    if save_submission and X_test is not None:
        preds = pipeline.predict_proba(X_test)[:, 1]
        sub_df = pd.DataFrame(
            {
                "id": test_ids if test_ids is not None else np.arange(len(preds)),
                "target": preds,
            }
        )
        sub_df.to_csv(submission_path, index=False)
        print(f"Saved submission to {submission_path} ({len(sub_df)} rows)")

    return record
