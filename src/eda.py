"""Exploratory data analysis and multicollinearity diagnostics."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from config import CORRELATION_THRESHOLD


def check_correlation(X, threshold: float = CORRELATION_THRESHOLD):
    """Compute pairwise feature correlation matrix and report pairs above threshold."""
    print("\n" + "=" * 50)
    print("CHECKING FEATURE CORRELATIONS")
    print("=" * 50)

    # pd.DataFrame.corr() handles NaNs pairwise instead of returning all-NaN
    corr_matrix = pd.DataFrame(X).corr().values
    high_corr_pairs = []
    n_features = X.shape[1]

    for i in range(n_features):
        for j in range(i + 1, n_features):
            val = corr_matrix[i, j]
            if not np.isnan(val) and abs(val) > threshold:
                high_corr_pairs.append((i, j, val))

    if not high_corr_pairs:
        print(f"No high correlations found (threshold={threshold})")
    else:
        print(f"Found {len(high_corr_pairs)} feature pairs with correlation > {threshold}")
        for i, j, corr in high_corr_pairs[:5]:
            print(f"  - Feature {i} & Feature {j}: {corr:.3f}")

    return corr_matrix


def calculate_r2_vif(X):
    """Calculate R-squared and Variance Inflation Factor (VIF) for each feature."""
    X_clean = SimpleImputer(strategy="median").fit_transform(X) if np.isnan(X).any() else X

    r_squares = []
    vifs = []
    for i in range(X_clean.shape[1]):
        target = X_clean[:, i]
        X_other = np.delete(X_clean, i, axis=1)
        r_2 = LinearRegression().fit(X_other, target).score(X_other, target)
        r_squares.append(r_2)
        vif = np.inf if np.isclose(1.0 - r_2, 0.0) else 1.0 / (1.0 - r_2)
        vifs.append(vif)

    high_vif = [f"feature {idx + 1} => {vif:.2f}" for idx, vif in enumerate(vifs) if vif > 10]
    if not high_vif:
        print("There isn't Multicollinearity....")
    else:
        print(high_vif)

    return r_squares, vifs
