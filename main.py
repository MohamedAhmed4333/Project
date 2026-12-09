"""Main entry point to run all pipeline experiments, save results/models/plots, and end with XGBoost."""

import argparse
import matplotlib

matplotlib.use("Agg")

from config import SEED
from src.data import load_data, set_seed
from src.eda import check_correlation
from src.models.experiments import (
    run_decision_tree_experiments,
    run_dummy_baseline,
    run_logistic_regression_experiments,
    run_neural_network_experiment,
    run_random_forest_experiment,
    run_xgboost_experiment,
)
from src.reporting import plot_metrics_summary_from_csv, plot_model_comparison, save_results


def parse_args():
    parser = argparse.ArgumentParser(description="Run ML pipeline experiments.")
    parser.add_argument(
        "--only",
        choices=["all", "dummy", "lr", "dt", "rf", "nn", "xgboost"],
        default="all",
        help="Run all experiments (default) or a specific model group.",
    )
    parser.add_argument(
        "--with-sfs",
        action="store_true",
        help="Include Sequential Feature Selection (SFS) experiment (disabled by default).",
    )
    parser.add_argument(
        "--with-autoencoder",
        action="store_true",
        help="Include AutoEncoder experiment (disabled by default).",
    )
    parser.add_argument(
        "--skip-nn",
        action="store_true",
        help="Skip B2BNeuron neural network experiment.",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Generate submission.csv from the final XGBoost model.",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retraining all models from scratch even if saved models exist.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Generate summary plots directly from outputs/results/experiment_results.csv without loading data or training.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)

    if args.plots_only:
        plot_metrics_summary_from_csv()
        return

    X_train, y_train, X_test, test_ids = load_data()
    all_records = []

    if args.only == "all":
        check_correlation(X_train)

    if args.only in ("all", "dummy"):
        all_records.append(run_dummy_baseline(X_train, y_train, force_retrain=args.retrain))

    if args.only in ("all", "lr"):
        all_records.extend(
            run_logistic_regression_experiments(
                X_train,
                y_train,
                X_test,
                include_sfs=args.with_sfs,
                include_autoencoder=args.with_autoencoder,
                force_retrain=args.retrain,
            )
        )

    if args.only in ("all", "dt"):
        all_records.extend(run_decision_tree_experiments(X_train, y_train, force_retrain=args.retrain))

    if args.only in ("all", "rf"):
        all_records.append(run_random_forest_experiment(X_train, y_train, force_retrain=args.retrain))

    if args.only in ("all", "nn") and not args.skip_nn:
        all_records.append(run_neural_network_experiment(X_train, y_train, force_retrain=args.retrain))

    # Always end with XGBoost when running all or xgboost
    if args.only in ("all", "xgboost"):
        all_records.append(
            run_xgboost_experiment(
                X_train,
                y_train,
                X_test=X_test,
                test_ids=test_ids,
                save_submission=args.submit,
                force_retrain=args.retrain,
            )
        )

    if all_records:
        save_results(all_records)
        plot_model_comparison(all_records)


if __name__ == "__main__":
    main()
