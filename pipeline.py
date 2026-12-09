# IMPORTS
# python -m pip install -r requirements.txt

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import KFold, cross_val_score, train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report, roc_curve, accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


np.random.seed(42)
torch.manual_seed(42)
print("Libraries imported successfully")


# Capping Transformer 

class Capping(BaseEstimator, TransformerMixin):
    def __init__(self, lower= 5, upper = 95):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        self.lower_bound_, self.upper_bound_ = np.nanpercentile(X, [self.lower, self.upper], axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(
            X,
            self.lower_bound_,
            self.upper_bound_
        )


class AutoEncoder(nn.Module):
    def __init__(self, input, hidden1, hidden2, classes =50):
        super().__init__()
        self.encoder = nn.Sequential(
        nn.Linear(input,hidden1),
        nn.ReLU(),
        nn.Linear(hidden1,hidden2),
        nn.ReLU(),
        nn.Linear(hidden2,classes)
        )

        self.decoder = nn.Sequential(
        nn.Linear(classes,hidden2),
        nn.ReLU(),
        nn.Linear(hidden2,hidden1),
        nn.ReLU(),
        nn.Linear(hidden1,input)
        )

    def forward(self,x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)

        return reconstructed,latent


class B2BNeuron(nn.Module):
    def __init__(self, input, hidden1, hidden2, hidden3, hidden4, hidden5, classes = 1):
        super().__init__()
        self.fc1 = nn.Linear(input, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.fc3 = nn.Linear(hidden2, hidden3)
        self.fc4 = nn.Linear(hidden3, hidden4)
        self.fc5 = nn.Linear(hidden4, hidden5)
        self.fc6 = nn.Linear(hidden5, classes)
        self.relu = nn.ReLU()

    def forward(self, X):
        X = self.fc1(X)
        X = self.relu(X)
        X = self.fc2(X)
        X = self.relu(X)
        X = self.fc3(X)
        X = self.relu(X)
        X = self.fc4(X)
        X = self.relu(X)
        X = self.fc5(X)
        X = self.relu(X)
        X = self.fc6(X)

        return X

      







# load data ..

def load_data(train_data_path = 'train.csv', test_data_path = 'test.csv'):
    print("\n" + "="*50)
    print("LOADING DATA")
    print("="*50)

    train_data = pd.read_csv(train_data_path)
    test_data = pd.read_csv(test_data_path)
    X_train = train_data.drop(columns=['target']).values
    y_train = train_data['target'].values
    
    cols_to_drop = [col for col in ['id', 'target'] if col in test_data.columns]
    if cols_to_drop:
        X_test = test_data.drop(columns= cols_to_drop).values
    else:
        X_test = test_data.values

    print(f"Samples = {X_train.shape[0]}, features = {X_train.shape[1]}")
    print(f"Test data: {X_test.shape[0]} samples, {X_test.shape[1]} features")
    print(f"Number of missing values : {np.sum(np.isnan(X_train))}")
    print(f"Number of each class : {np.bincount(y_train)}")

    return X_train,y_train,X_test


# Handling Missing Values ...

def handle_missing_values(X_train, X_test, strategy):
    print("\n" + "="*50)
    print("HANDLING MISSING VALUES")
    print("="*50)
    
    X_train_imputed = X_train.copy()
    X_test_imputed = X_test.copy()
    train_mean = np.nanmean(X_train_imputed,axis=0)
    train_median = np.nanmedian(X_train_imputed,axis=0)
    if strategy == 'mean':
        X_train_imputed = np.nan_to_num(X_train_imputed, nan= train_mean)
        X_test_imputed = np.nan_to_num(X_test_imputed, nan= train_mean)
    elif strategy == 'median':
        X_train_imputed = np.nan_to_num(X_train_imputed, nan=train_median)
        X_test_imputed = np.nan_to_num(X_test_imputed, nan= train_median)

    print(f"Missing values after imputation:")
    print(f"  Training: {np.sum(np.isnan(X_train_imputed))}")
    print(f"  Test: {np.sum(np.isnan(X_test_imputed))}")
    return X_train_imputed, X_test_imputed

# Handling Outliers

def detect_outliers_iqr(X_train, X_test, multiplier):
    print("\n" + "="*50)
    print(f"Detect the outliers using IQR")
    print("="*50)
    Q1, Q3 = np.percentile(X_train, [25, 75], axis= 0)
    IQR = Q3-Q1
    upper_bounds = Q3 + (multiplier*IQR)
    lower_bounds = Q1 - (multiplier*IQR)

    mask = (X_train > upper_bounds) | (X_train < lower_bounds)
    test_mask = (X_test > upper_bounds) | (X_test < lower_bounds)

    total_values = X_train.shape[0] * X_train.shape[1]
    outlier_percentage = (np.sum(mask) / total_values) * 100
    outlier_mask = np.any(mask, axis=1)
    n_raws_deleted = np.sum(outlier_mask)

    total_values_test = X_test.shape[0] * X_test.shape[1]
    outlier_percentage_test = (np.sum(test_mask) / total_values_test) * 100
    outlier_mask_test = np.any(test_mask, axis=1)
    n_raws_deleted_test = np.sum(outlier_mask_test)

    print(f"Number of outliers (Train) : {np.sum(mask)}  , {outlier_percentage} , Number of samples : {n_raws_deleted}")

    print(f"Number of outliers (Test) : {np.sum(test_mask)}  , {outlier_percentage_test} , Number of samples : {n_raws_deleted_test}")
    return outlier_mask, outlier_mask_test

def remove_outliers(X_train, y_train, X_test, train_mask, test_mask):
    X_clean = X_train[~train_mask]
    y_clean = y_train[~train_mask]
    X_test_cleaned = X_test[~test_mask]
    return X_clean, y_clean, X_test_cleaned

def capping(X_train, X_test, lower= 5, upper = 95):
    print("\n" + "="*50)
    print(f"CAPPING OUTLIERS (Winsorization)")
    print(f"Bounds derived from Train: {lower}th - {upper}th percentiles")
    print("="*50)

    lower_bound, upper_bound = np.nanpercentile(X_train, [lower, upper], axis=0)
    X_clipped_train = np.clip(X_train, lower_bound, upper_bound)
    train_clipped_mask = X_clipped_train != X_train
    n_train_clipped_values = np.sum(train_clipped_mask)

    X_test_clipped = np.clip(X_test, lower_bound, upper_bound)
    test_clipped_mask = X_test_clipped != X_test
    n_test_clipped_values = np.sum(test_clipped_mask)

    print(f"Numebr of outliers (Train) : {n_train_clipped_values}")
    print(f"Numebr of outliers (Test) : {n_test_clipped_values}")
    return X_clipped_train, X_test_clipped


# Check Correlation

def check_correlation(X, threshold = 0.8):
    print("\n" + "="*50)
    print("CHECKING FEATURE CORRELATIONS")
    print("="*50)

    corr_matrix = np.corrcoef(X.T)
    high_corr_pairs = []
    n_features = X.shape[1]
    
    for i in range(n_features):
        for j in range(i+1, n_features):
            if abs(corr_matrix[i, j]) > threshold:
                high_corr_pairs.append((i, j, corr_matrix[i, j]))
    
    if len(high_corr_pairs) == 0:
        print(f"No high correlations found (threshold={threshold})")
    else:
        print(f"Found {len(high_corr_pairs)} feature pairs with correlation > {threshold}")
        for i, j, corr in high_corr_pairs[:5]: 
            print(f"  - Feature {i} & Feature {j}: {corr:.3f}")
    
    return corr_matrix

# Check Correlation

def calculate_R2_VIF(X):
    R_square = []
    VIF = []
    for i in range(X.shape[1]):
        target = X[:,i]
        X_new = np.delete(X, i, axis=1)
        model = LinearRegression()
        r_2 = model.fit(X_new, target).score(X_new,target)
        R_square.append(r_2)
        vif = 1/(1-r_2)
        VIF.append(vif)
    label = [f"feature {idx+1} => {vif}" for idx ,vif in enumerate(VIF) if vif > 10]
    if len(label) == 0:
        print("There isn't Multicollinearity....")
    else:
        print(label)
    return R_square,VIF

# Z_scoring

def apply_Zscoring(X_train, X_test):
    print("\n" + "="*50)
    print("APPLYING Z-SCORE NORMALIZATION")
    print("="*50)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Normalized {X_train.shape[1]} features")
    print(f"Training data: mean={np.mean(X_train_scaled):.6f}, std={np.std(X_train_scaled):.6f}")
    print(f"Test data: mean={np.mean(X_test_scaled):.6f}, std={np.std(X_test_scaled):.6f}")
    return X_train_scaled, X_test_scaled

# Helper Function

# Evaluate the model

def evaluate_the_model(model, X, y, model_type = 'sklearn'):
    if model_type == 'sklearn':
        y_pred_proba = model.predict_proba(X)[:, 1]
    else:
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X)
            y_pred_proba = model(X_tensor).numpy().flatten()

    auc_socre = roc_auc_score(y, y_pred_proba)
    fpr, tpr, thresholds = roc_curve(y, y_pred_proba)
    plt.plot(fpr, tpr, label=f'AUC = {auc_socre:.3f}')
    plt.plot([0, 1], [0, 1], linestyle='--')

    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.show()



# Experiment 1 (Logistic Regression)

def train_logistic_regression(X_train, y_train, penalty='l1', c=1.0):
    model = LogisticRegression(
        penalty=penalty,
        solver='liblinear',
        C=c,
        max_iter=1000,
        random_state=42
    )
    model.fit(X_train, y_train)

    if(penalty == 'l1'):
        print(f"Number of Zeros Coef_ : {np.sum(model.coef_ == 0)}")
    
    print("Model Trained Successfully....")
    return model

def corss_validate_model(X_train, y_train, penalty='l1', c=1.0, n_folds = 5):
    model = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('capping', Capping()),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
        penalty=penalty,
        C=c,
        max_iter=1000,
        solver='liblinear',
        random_state=42
    ))
    ])

    cv = StratifiedKFold(
        n_splits=n_folds,
        shuffle= True,
        random_state= 42
    )

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        n_jobs=-1,
        scoring= 'roc_auc'
    )

    return np.mean(cv_scores), np.std(cv_scores), cv_scores

# PCA 
# not good it gives us 95 feature
def apply_pca(X_train, X_test, n_components = 0.95):
    print("\n" + "="*50)
    print("Apply PCA ....")
    print("="*50)
    pca = PCA(n_components=n_components, random_state=42)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    if(n_components < 1):
        print(f"Number of Components : {pca.n_components_}")
    print("Explained Variance:",np.sum(pca.explained_variance_ratio_) * 100)
    return X_train_pca, X_test_pca


# Apply SFS  (Forward | Backward)

def apply_sfs(X_train, y_train, X_test, direction, n_features):
    estimator = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('capping', Capping()),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
        max_iter=1000,
        solver='liblinear',
        random_state=42
    ))
    ])

    cv = StratifiedKFold(
        n_splits= 5,
        shuffle= True,
        random_state= 42
    )

    sfs = SequentialFeatureSelector(
        estimator=estimator,
        n_features_to_select=n_features,
        direction=direction,
        cv=cv,
        n_jobs=-1,
        scoring='roc_auc'
    )

    print("Running SFS ")
    X_train_sfs = sfs.fit_transform(X_train, y_train)
    X_test_sfs = sfs.transform(X_test)

    selected_features = sfs.get_support(indices=True)
    print(f"selected features : {selected_features[:10]} => first 10 Features")
    return X_train_sfs, X_test_sfs


# Apply AutoEncoder

def apply_AutoEncoder(X_train, X_test):
    model = AutoEncoder(100,75,60,50)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    epochs = 10000
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    losses = []
    for epoch in range(epochs):
        model.train()
        reconstructed, latent = model(X_train_tensor)
        loss = criterion(reconstructed, X_train_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    model.eval()
    with torch.no_grad():
        _, train_latent = model(X_train_tensor)
        _, test_latent = model(X_test_tensor)
        train_latent_np = train_latent.cpu().numpy()
        test_latent_np = test_latent.cpu().numpy()

    return train_latent_np, test_latent_np, losses[-1]





# Neural Network Approch

def train_using_B2BNeuron(X_train, y_train, X_val, y_val, lr, epochs):

    model = B2BNeuron(100, 512, 256, 128, 64, 32)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr = lr)

    for epoch in range(epochs):
        model.train()
        outputs = model(X_train)
        loss = criterion(outputs, y_train.float().view(-1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
          model.eval()
          with torch.no_grad():
            train_outputs = model(X_train)
            val_outputs = model(X_val)
            train_loss = criterion(train_outputs, y_train.float().view(-1, 1))
            val_loss = criterion(val_outputs, y_val.float().view(-1, 1))
            train_proba = torch.sigmoid(train_outputs)
            val_proba = torch.sigmoid(val_outputs)
            train_pred = (train_proba > 0.5).squeeze(1).long()
            val_pred = (val_proba > 0.5).squeeze(1).long()
            train_acc = (train_pred == y_train).float().mean().item()
            val_acc = (val_pred == y_val).float().mean().item()
            print(
                f"Epoch: {epoch}, "
                f"Train_Loss: {train_loss.item():.6f}, "
                f"Train_Accuracy: {train_acc:.4f}, "
                f"Val_Loss: {val_loss.item():.6f}, "
                f"Val_Accuracy: {val_acc:.4f}"
            )
            

    model.eval()
    with torch.no_grad():
        train_outputs = model(X_train)
        val_outputs = model(X_val)
        train_loss = criterion(train_outputs, y_train.float().view(-1, 1))
        val_loss = criterion(val_outputs, y_val.float().view(-1, 1))
        train_proba = torch.sigmoid(train_outputs)
        val_proba = torch.sigmoid(val_outputs)
        train_pred = (train_proba > 0.5).squeeze(1).long()
        val_pred = (val_proba > 0.5).squeeze(1).long()
        train_acc = (train_pred == y_train).float().mean().item()
        val_acc = (val_pred == y_val).float().mean().item()

    return train_loss, val_loss, train_acc, val_acc


def cross_validation(X_train, y_train, lr, epochs, n_folds = 5):
    lr_results = {}
    kf = StratifiedKFold(n_splits= n_folds, shuffle=True, random_state= 42)
    for lrr in lr:
        fold_val_accs = []
        fold_train_accs = []
        fold_val_loss = []
        fold_train_loss = []
        for fold,(train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
            X_train_fold = X_train[train_idx]
            y_train_fold = y_train[train_idx]
            X_val_fold = X_train[val_idx]
            y_val_fold = y_train[val_idx]

            scaler = StandardScaler()
            X_train_fold = scaler.fit_transform(X_train_fold)
            X_val_fold = scaler.transform(X_val_fold)

            X_train_tensor = torch.FloatTensor(X_train_fold)
            y_train_tensor = torch.FloatTensor(y_train_fold)
            X_val_tensor = torch.FloatTensor(X_val_fold)
            y_val_tensor = torch.FloatTensor(y_val_fold)
            print("\n" + "="*50)
            print(f"Starting Fold: {fold} for lr : {lrr}")
            train_loss, val_loss, train_acc, val_acc = train_using_B2BNeuron(
                X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor, lrr, epochs
            )
            print(f"train_loss : {train_loss} \n train_acc : {train_acc} \n val_loss : {val_loss} \n val_acc : {val_acc}")
            print("\n" + "="*50)
            fold_val_accs.append(val_acc)
            fold_train_accs.append(train_acc)
            fold_val_loss.append(val_loss.item())
            fold_train_loss.append(train_loss.item())

        mean_acc = np.mean(fold_val_accs)
        std_acc = np.std(fold_val_accs)
        mean_train_acc = np.mean(fold_train_accs)

        lr_results[lrr] = {
            'mean_acc_Val': mean_acc,
            'std_acc_Val': std_acc,
            'mean_train_acc': mean_train_acc,
            'fold_accs': fold_val_accs,
            'fold_train_accs': fold_train_accs,
            'fold_val_loss' : fold_val_loss,
            'fold_train_loss' : fold_train_loss
        }

    return lr_results


    











# Test

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

def train_random_forest(X_train, y_train):
    experiments = [
    # {'max_depth': 5, 'min_samples_leaf': 10},
    # {'max_depth': 7, 'min_samples_leaf': 10},
    # {'max_depth': 10, 'min_samples_leaf': 20},
    # {'max_depth': 10, 'min_samples_leaf': 30},
    # {'max_depth': 15, 'min_samples_leaf': 20},
    # {'max_depth': 15, 'min_samples_leaf': 30},
    # {'n_estimators': 300,'max_depth': 15, 'min_samples_leaf': 20},
    # {'n_estimators': 500,'max_depth': 15, 'min_samples_leaf': 20},
    # {'n_estimators': 700,'max_depth': 15, 'min_samples_leaf': 20},
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 10},
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 20},
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 30},
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 40},
    # # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 40}
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 60},
    # {'n_estimators': 1000,'max_depth': 15, 'min_samples_leaf': 20,'min_samples_split': 80},
    # {'max_features': 'sqrt'},
    # {'max_features': 0.2},
    # {'max_features': 0.3},
    # {'max_features': 0.5},
    # {'max_features': 0.7},
    # {'max_features': 1.0}
    ]
    for params in experiments:

        estimator = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('capping', Capping()),
            ('classifier', RandomForestClassifier(
                n_estimators=1000,
                max_depth=15,
                min_samples_split=40,
                min_samples_leaf=20,
                max_features='sqrt',
                class_weight='balanced',
                random_state=42,
                n_jobs=-1,
                **params
            ))
        ])

        cv = StratifiedKFold(
            n_splits=4,
            shuffle=True,
            random_state=42
        )

        scoring = {
            'accuracy': 'accuracy',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }

        cv_results = cross_validate(
            estimator,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )

        for metric in ['accuracy', 'f1', 'roc_auc']:

            train_scores = cv_results[f'train_{metric}']
            val_scores = cv_results[f'test_{metric}']

            print(f"\n{metric.upper()}")

            print(f"Train Mean: {train_scores.mean():.4f}")
            print(f"Validation Mean: {val_scores.mean():.4f}")

            print(f"Train Std: {train_scores.std():.4f}")
            print(f"Validation Std: {val_scores.std():.4f}")

            print(f"Gap: {train_scores.mean() - val_scores.mean():.4f}")



def train_using_decision_tree(X_train, y_train):
    experiments = [
    {'max_depth': 3, 'min_samples_leaf': 5},
    {'max_depth': 5, 'min_samples_leaf': 5},
    {'max_depth': 7, 'min_samples_leaf': 5},
    {'max_depth': 10, 'min_samples_leaf': 5},
    {'max_depth': 15, 'min_samples_leaf': 5},
    {'max_depth': 20, 'min_samples_leaf': 10},
    {'max_depth': 20, 'min_samples_leaf': 20},
    {'max_depth': 20, 'min_samples_leaf': 50}
    ]
    for params in experiments:

        estimator = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('capping', Capping()),
            ('classifier', DecisionTreeClassifier(
            criterion='gini',
            random_state=42, 
            **params
            ))
        ])

        cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

        scoring = {
        'accuracy': 'accuracy',
        'f1': 'f1',
        'roc_auc': 'roc_auc'
        }

        cv_results = cross_validate(
        estimator,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
        )

        for metric in ['accuracy', 'f1', 'roc_auc']:

            train_scores = cv_results[f'train_{metric}']
            val_scores = cv_results[f'test_{metric}']

            print(f"\n{metric.upper()}")

            print(f"Train Mean: {train_scores.mean():.4f}")
            print(f"Validation Mean: {val_scores.mean():.4f}")

            print(f"Train Std: {train_scores.std():.4f}")
            print(f"Validation Std: {val_scores.std():.4f}")

            print(f"Gap: {train_scores.mean() - val_scores.mean():.4f}")
    

from sklearn.dummy import DummyClassifier
def evaluate_dummy_classifier(X_train, y_train):

    dummy = DummyClassifier(strategy='most_frequent')

    cv = StratifiedKFold(
        n_splits=4,
        shuffle=True,
        random_state=42
    )

    scoring = {
        'accuracy': 'accuracy',
        'f1': 'f1',
        'roc_auc': 'roc_auc'
    }

    cv_results = cross_validate(
        dummy,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    for metric in ['accuracy', 'f1', 'roc_auc']:
        scores = cv_results[f'test_{metric}']

        print(f"\n{metric.upper()}")
        print(f"Validation Mean: {scores.mean():.4f}")
        print(f"Validation Std: {scores.std():.4f}")


def train_XGBoost(X_train, y_train):
    from xgboost import XGBClassifier

    # xgb_model = XGBClassifier(
    #     n_estimators=500,
    #     learning_rate=0.05,
    #     max_depth=4,
    #     min_child_weight=5,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     gamma=0,
    #     reg_alpha=0,
    #     reg_lambda=5,
    #     objective='binary:logistic',
    #     eval_metric='logloss',
    #     tree_method='hist',
    #     random_state=42,
    #     n_jobs=1
    # )
    
    # xgb_model = XGBClassifier(
    #     n_estimators=700,
    #     learning_rate=0.05,
    #     max_depth=8,
    #     min_child_weight=190,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     gamma=0,
    #     reg_alpha=0,
    #     reg_lambda=5,
    #     objective='binary:logistic',
    #     eval_metric='logloss',
    #     tree_method='hist',
    #     random_state=42,
    #     n_jobs=1
    # )

    # xgb_model = XGBClassifier(
    #     n_estimators=1700,
    #     learning_rate=0.05,
    #     max_depth=8,
    #     min_child_weight=200,
    #     subsample=0.8,
    #     colsample_bytree=0.8,
    #     gamma=0,
    #     reg_alpha=0,
    #     reg_lambda=5,
    #     objective='binary:logistic',
    #     eval_metric='logloss',
    #     tree_method='hist',
    #     random_state=42,
    #     n_jobs=1
    # )
    xgb_model = XGBClassifier(
        n_estimators=1700,
        learning_rate=0.05,
        max_depth=8,
        min_child_weight=200,
        subsample=0.8,
        colsample_bytree=0.8,
        gamma=0,
        reg_alpha=0,
        reg_lambda=5,
        objective='binary:logistic',
        eval_metric='logloss',
        tree_method='hist',
        random_state=42,
        n_jobs=1
    )
    pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('capping', Capping()),
    ('classifier', xgb_model)
    ])

    cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
    )
    scoring = {
    'accuracy': 'accuracy',
    'f1': 'f1',
    'roc_auc': 'roc_auc'
    }

    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=-1
    )
    metrics = ['accuracy', 'f1', 'roc_auc']

    for metric in metrics:
        train_scores = results[f'train_{metric}']
        val_scores = results[f'test_{metric}']

        print(f'\n{metric.upper()}')
        print(f'Train Mean: {train_scores.mean():.4f}')
        print(f'Validation Mean: {val_scores.mean():.4f}')
        print(f'Train Std: {train_scores.std():.4f}')
        print(f'Validation Std: {val_scores.std():.4f}')
        print(f'Gap: {train_scores.mean() - val_scores.mean():.4f}')





    
def main():
    # Load Data ...
    X_train, y_train, X_test = load_data()
    # Handling Missing Values ...
    # X_train, X_test = handle_missing_values(X_train, X_test, strategy='median')
    #Handling Outliers ...
    # First Option
    # outlier_mask_train, outlier_mask_test = detect_outliers_iqr(X_train, X_test, multiplier = 1.5)
    # X_train, y_train, X_test = remove_outliers(X_train, y_train, X_test, outlier_mask_train,outlier_mask_test)
    # Second Option
    # X_train, X_test = capping(X_train, X_test)

    # Check Correlation ...
    corr_matrix = check_correlation(X_train)

    # Check MultiCollinearity ...
    # R_2, VIF = calculate_R2_VIF(X_train)

    # Apply Z_Scoring
    # X_train_scaled, X_test_scaled = apply_Zscoring(X_train, X_test)

    # ---------------------------------------------------------------------------
        # Experiment 1 (Logistic Regression) ....
    # ---------------------------------------------------------------------------

    

    # model = train_logistic_regression(X_train_scaled, y_train,penalty='l1')
    # evaluate_the_model(model, X_train_scaled, y_train)


    # ---------------------------------------------------------------------------
        # Experiment 2 (Logistic Regression + PCA) ....
    # ---------------------------------------------------------------------------

    # X_train_pca, X_test_pca = apply_pca(X_train_scaled, X_test_scaled)
    # model = train_logistic_regression(X_train_pca, y_train, penalty='l2')
    # evaluate_the_model(model, X_train_pca, y_train)



    # lr_mean_pca, lr_std_pca, lr_scores_pca = corss_validate_model(X_train_pca, y_train)
    # print(
    #     f"\n Mean : {lr_mean_pca} ,  Std : {lr_std_pca} \n {lr_scores_pca}"
    # )

    # ---------------------------------------------------------------------------
        # Experiment 3 (Logistic Regression + Feature Selection) ....
    # ---------------------------------------------------------------------------

    # X_train, X_test = handle_missing_values(X_train, X_test, strategy='median')
    # X_train_sfs, X_test_sfs = apply_sfs(X_train, y_train, X_test, direction='forward', n_features=30)
    # X_train, X_test = capping(X_train_sfs, X_test_sfs)
    # X_train_scaled, X_test_scaled = apply_Zscoring(X_train, X_test)
    # model = train_logistic_regression(X_train_scaled, y_train, penalty='l2')
    # evaluate_the_model(model, X_train_scaled, y_train)
    

    # ---------------------------------------------------------------------------
    #     Experiment 4 (Logistic Regression + AutoEncoder) ....
    # ---------------------------------------------------------------------------

    # X_train, X_test = handle_missing_values(X_train, X_test, strategy='median')

    # X_train, X_test = capping(X_train, X_test)

    # X_train_scaled, X_test_scaled = apply_Zscoring(X_train, X_test)
    # X_train_latent, X_test_latent, loss = apply_AutoEncoder(X_train_scaled, X_test_scaled)
    # print(f"Loss After AutoEncoder = {loss}")
    # model = train_logistic_regression(X_train_latent, y_train, penalty='l2')

    # evaluate_the_model(model, X_train_latent, y_train)


    # ---------------------------------------------------------------------------
    #     T.................E...............S...............T
    # ---------------------------------------------------------------------------

    # X_train, X_test = handle_missing_values(X_train, X_test, strategy='median')

    # X_train, X_test = capping(X_train, X_test)

    # X_train_scaled, X_test_scaled = apply_Zscoring(X_train, X_test)
    # model = train_random_forest(X_train_scaled, y_train, X_test_scaled)


    # ---------------------------------------------------------------------------
    #     MY MODEL
    # ---------------------------------------------------------------------------



    # X_train_latent, X_test_latent, loss = apply_AutoEncoder(X_train_scaled, X_test_scaled)
    # print(f"Loss After AutoEncoder = {loss}")

    # X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    # X_train, X_test = handle_missing_values(X_train, X_test, strategy='median')

    # X_train, X_test = capping(X_train, X_test)

    # X_train_scaled, X_test_scaled = apply_Zscoring(X_train, X_test)
    # train_loss, val_loss, train_acc, val_acc = train_using_B2BNeuron(X_train, y_train, X_test, y_test, 0.01, 1000)
    # print(f"train_loss: {train_loss}\n val_loss: {val_loss}\n train_acc: {train_acc}\n val_acc: {val_acc}")

    train_XGBoost(X_train, y_train)

    # evaluate_dummy_classifier(X_train, y_train)




if __name__ == "__main__":
    main()


