"""Preprocessing transformers, outlier handling, scaling, PCA, and SFS."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from config import (
    CAPPING_LOWER,
    CAPPING_UPPER,
    IMPUTE_STRATEGY,
    PCA_N_COMPONENTS,
    SEED,
    SFS_DIRECTION,
    SFS_N_FEATURES,
)


class Capping(BaseEstimator, TransformerMixin):
    """Winsorize features to [lower, upper] percentiles learned on training data."""

    def __init__(self, lower: float = CAPPING_LOWER, upper: float = CAPPING_UPPER):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_bound_, self.upper_bound_ = np.nanpercentile(
            X, [self.lower, self.upper], axis=0
        )
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_bound_, self.upper_bound_)


def build_sklearn_pipeline(
    classifier,
    use_scaler: bool = False,
    imputer_strategy: str = IMPUTE_STRATEGY,
    capping_lower: float = CAPPING_LOWER,
    capping_upper: float = CAPPING_UPPER,
) -> Pipeline:
    """Build a standard preprocessing + classifier sklearn Pipeline."""
    steps = [
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
        ("capping", Capping(lower=capping_lower, upper=capping_upper)),
    ]
    if use_scaler:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", classifier))
    return Pipeline(steps)


def handle_missing_values(X_train, X_test, strategy: str = IMPUTE_STRATEGY):
    """Impute missing values using statistics learned from X_train."""
    print("\n" + "=" * 50)
    print("HANDLING MISSING VALUES")
    print("=" * 50)

    imputer = SimpleImputer(strategy=strategy)
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    print("Missing values after imputation:")
    print(f"  Training: {np.sum(np.isnan(X_train_imputed))}")
    print(f"  Test: {np.sum(np.isnan(X_test_imputed))}")
    return X_train_imputed, X_test_imputed


def detect_outliers_iqr(X_train, X_test, multiplier: float = 1.5):
    """Detect outliers in X_train and X_test using train IQR bounds."""
    print("\n" + "=" * 50)
    print("Detect the outliers using IQR")
    print("=" * 50)

    q1, q3 = np.nanpercentile(X_train, [25, 75], axis=0)
    iqr = q3 - q1
    upper_bounds = q3 + (multiplier * iqr)
    lower_bounds = q1 - (multiplier * iqr)

    mask = (X_train > upper_bounds) | (X_train < lower_bounds)
    test_mask = (X_test > upper_bounds) | (X_test < lower_bounds)

    outlier_pct = (np.sum(mask) / mask.size) * 100
    outlier_mask = np.any(mask, axis=1)

    outlier_pct_test = (np.sum(test_mask) / test_mask.size) * 100
    outlier_mask_test = np.any(test_mask, axis=1)

    print(
        f"Number of outliers (Train) : {np.sum(mask)}, "
        f"{outlier_pct:.2f}%, Number of samples : {np.sum(outlier_mask)}"
    )
    print(
        f"Number of outliers (Test) : {np.sum(test_mask)}, "
        f"{outlier_pct_test:.2f}%, Number of samples : {np.sum(outlier_mask_test)}"
    )
    return outlier_mask, outlier_mask_test


def remove_outliers(X_train, y_train, train_mask):
    """Remove outlier rows from training data only (never drop test rows)."""
    return X_train[~train_mask], y_train[~train_mask]


def capping(X_train, X_test, lower: float = CAPPING_LOWER, upper: float = CAPPING_UPPER):
    """Winsorize X_train and X_test using percentile bounds derived from X_train."""
    print("\n" + "=" * 50)
    print("CAPPING OUTLIERS (Winsorization)")
    print(f"Bounds derived from Train: {lower}th - {upper}th percentiles")
    print("=" * 50)

    capper = Capping(lower=lower, upper=upper)
    X_train_clipped = capper.fit_transform(X_train)
    X_test_clipped = capper.transform(X_test)

    print(f"Number of outliers clipped (Train) : {np.sum(X_train_clipped != X_train)}")
    print(f"Number of outliers clipped (Test) : {np.sum(X_test_clipped != X_test)}")
    return X_train_clipped, X_test_clipped


def apply_zscoring(X_train, X_test):
    """Apply StandardScaler fit on X_train to both X_train and X_test."""
    print("\n" + "=" * 50)
    print("APPLYING Z-SCORE NORMALIZATION")
    print("=" * 50)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Normalized {X_train.shape[1]} features")
    print(
        f"Training data: mean={np.mean(X_train_scaled):.6f}, "
        f"std={np.std(X_train_scaled):.6f}"
    )
    print(
        f"Test data: mean={np.mean(X_test_scaled):.6f}, "
        f"std={np.std(X_test_scaled):.6f}"
    )
    return X_train_scaled, X_test_scaled


def apply_pca(X_train, X_test, n_components=PCA_N_COMPONENTS, random_state: int = SEED):
    """Fit PCA on X_train and transform both X_train and X_test."""
    print("\n" + "=" * 50)
    print("Apply PCA ....")
    print("=" * 50)

    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    if isinstance(n_components, float) and n_components < 1:
        print(f"Number of Components : {pca.n_components_}")
    print("Explained Variance:", np.sum(pca.explained_variance_ratio_) * 100)
    return X_train_pca, X_test_pca


def apply_sfs(
    X_train,
    y_train,
    X_test,
    direction: str = SFS_DIRECTION,
    n_features: int = SFS_N_FEATURES,
    random_state: int = SEED,
):
    """Run SequentialFeatureSelector with a LogisticRegression pipeline."""
    estimator = build_sklearn_pipeline(
        LogisticRegression(max_iter=1000, solver="liblinear", random_state=random_state),
        use_scaler=True,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    sfs = SequentialFeatureSelector(
        estimator=estimator,
        n_features_to_select=n_features,
        direction=direction,
        cv=cv,
        n_jobs=-1,
        scoring="roc_auc",
    )

    print(f"Running SFS (direction={direction}, n_features={n_features})...")
    X_train_sfs = sfs.fit_transform(X_train, y_train)
    X_test_sfs = sfs.transform(X_test)

    selected_features = sfs.get_support(indices=True)
    print(f"Selected features (first 10): {selected_features[:10]}")
    return X_train_sfs, X_test_sfs
