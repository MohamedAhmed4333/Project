"""Central configuration for paths, seeds, and model hyperparameters."""

SEED = 42

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUBMISSION_PATH = "submission.csv"

# Outputs
OUTPUT_DIR = "outputs"
MODELS_DIR = "outputs/models"
RESULTS_DIR = "outputs/results"
PLOTS_DIR = "outputs/plots"

# Preprocessing
IMPUTE_STRATEGY = "median"
CAPPING_LOWER = 5
CAPPING_UPPER = 95
CORRELATION_THRESHOLD = 0.8

# Dimensionality reduction / Feature selection
PCA_N_COMPONENTS = 0.95
SFS_DIRECTION = "forward"
SFS_N_FEATURES = 30

# Cross-validation
CV_FOLDS = 4
LR_CV_FOLDS = 5

# AutoEncoder
AUTOENCODER_PARAMS = {
    "hidden1": 75,
    "hidden2": 60,
    "latent_dim": 50,
    "lr": 0.01,
    "epochs": 10000,
}

# B2BNeuron
B2B_NEURON_PARAMS = {
    "hidden1": 512,
    "hidden2": 256,
    "hidden3": 128,
    "hidden4": 64,
    "hidden5": 32,
    "lr": 0.01,
    "epochs": 1000,
}

# Decision Tree experiments
DECISION_TREE_EXPERIMENTS = [
    {"max_depth": 3, "min_samples_leaf": 5},
    {"max_depth": 5, "min_samples_leaf": 5},
    {"max_depth": 7, "min_samples_leaf": 5},
    {"max_depth": 10, "min_samples_leaf": 5},
    {"max_depth": 15, "min_samples_leaf": 5},
    {"max_depth": 20, "min_samples_leaf": 10},
    {"max_depth": 20, "min_samples_leaf": 20},
    {"max_depth": 20, "min_samples_leaf": 50},
]

# Random Forest active configuration
RANDOM_FOREST_PARAMS = {
    "n_estimators": 1000,
    "max_depth": 15,
    "min_samples_split": 40,
    "min_samples_leaf": 20,
    "max_features": "sqrt",
    "class_weight": "balanced",
    "random_state": SEED,
    "n_jobs": -1,
}

# XGBoost active configuration
XGBOOST_PARAMS = {
    "n_estimators": 1700,
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 200,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "gamma": 0,
    "reg_alpha": 0,
    "reg_lambda": 5,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": SEED,
    "n_jobs": 1,
}
