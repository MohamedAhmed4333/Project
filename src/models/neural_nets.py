"""PyTorch AutoEncoder and B2BNeuron models and training loops."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from config import AUTOENCODER_PARAMS, B2B_NEURON_PARAMS, SEED


class AutoEncoder(nn.Module):
    """Symmetric MLP AutoEncoder for latent feature extraction."""

    def __init__(self, input_dim: int, hidden1: int = 75, hidden2: int = 60, latent_dim: int = 50):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, input_dim),
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        return reconstructed, latent


class B2BNeuron(nn.Module):
    """6-layer MLP binary classifier outputting logits."""

    def __init__(
        self,
        input_dim: int,
        hidden1: int = 512,
        hidden2: int = 256,
        hidden3: int = 128,
        hidden4: int = 64,
        hidden5: int = 32,
        num_classes: int = 1,
    ):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden3),
            nn.ReLU(),
            nn.Linear(hidden3, hidden4),
            nn.ReLU(),
            nn.Linear(hidden4, hidden5),
            nn.ReLU(),
            nn.Linear(hidden5, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def apply_autoencoder(
    X_train,
    X_test,
    hidden1: int = AUTOENCODER_PARAMS["hidden1"],
    hidden2: int = AUTOENCODER_PARAMS["hidden2"],
    latent_dim: int = AUTOENCODER_PARAMS["latent_dim"],
    lr: float = AUTOENCODER_PARAMS["lr"],
    epochs: int = AUTOENCODER_PARAMS["epochs"],
):
    """Train AutoEncoder on X_train and return latent representations for train and test."""
    input_dim = X_train.shape[1]
    model = AutoEncoder(input_dim=input_dim, hidden1=hidden1, hidden2=hidden2, latent_dim=latent_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    X_train_tensor = torch.as_tensor(X_train, dtype=torch.float32)
    X_test_tensor = torch.as_tensor(X_test, dtype=torch.float32)

    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        reconstructed, _ = model(X_train_tensor)
        loss = criterion(reconstructed, X_train_tensor)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        last_loss = loss.item()

    model.eval()
    with torch.no_grad():
        _, train_latent = model(X_train_tensor)
        _, test_latent = model(X_test_tensor)

    return train_latent.cpu().numpy(), test_latent.cpu().numpy(), last_loss


def _evaluate_b2b_metrics(model, criterion, X_train_t, y_train_t, X_val_t, y_val_t):
    """Compute train and validation loss/accuracy for B2BNeuron."""
    model.eval()
    with torch.no_grad():
        train_outputs = model(X_train_t)
        val_outputs = model(X_val_t)
        train_loss = criterion(train_outputs, y_train_t.view(-1, 1))
        val_loss = criterion(val_outputs, y_val_t.view(-1, 1))

        train_pred = (torch.sigmoid(train_outputs) > 0.5).squeeze(1).long()
        val_pred = (torch.sigmoid(val_outputs) > 0.5).squeeze(1).long()
        train_acc = (train_pred == y_train_t.long()).float().mean().item()
        val_acc = (val_pred == y_val_t.long()).float().mean().item()

    return train_loss.item(), val_loss.item(), train_acc, val_acc


def train_b2b_neuron(
    X_train,
    y_train,
    X_val,
    y_val,
    lr: float = B2B_NEURON_PARAMS["lr"],
    epochs: int = B2B_NEURON_PARAMS["epochs"],
):
    """Train B2BNeuron and return (model, history, final_metrics)."""
    X_train_t = torch.as_tensor(X_train, dtype=torch.float32)
    y_train_t = torch.as_tensor(y_train, dtype=torch.float32)
    X_val_t = torch.as_tensor(X_val, dtype=torch.float32)
    y_val_t = torch.as_tensor(y_val, dtype=torch.float32)

    model = B2BNeuron(
        input_dim=X_train_t.shape[1],
        hidden1=B2B_NEURON_PARAMS["hidden1"],
        hidden2=B2B_NEURON_PARAMS["hidden2"],
        hidden3=B2B_NEURON_PARAMS["hidden3"],
        hidden4=B2B_NEURON_PARAMS["hidden4"],
        hidden5=B2B_NEURON_PARAMS["hidden5"],
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        outputs = model(X_train_t)
        loss = criterion(outputs, y_train_t.view(-1, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            tr_loss, va_loss, tr_acc, va_acc = _evaluate_b2b_metrics(
                model, criterion, X_train_t, y_train_t, X_val_t, y_val_t
            )
            history["epoch"].append(epoch)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            if epoch % 10 == 0:
                print(
                    f"Epoch: {epoch}, "
                    f"Train_Loss: {tr_loss:.6f}, Train_Accuracy: {tr_acc:.4f}, "
                    f"Val_Loss: {va_loss:.6f}, Val_Accuracy: {va_acc:.4f}"
                )

    tr_loss, va_loss, tr_acc, va_acc = _evaluate_b2b_metrics(
        model, criterion, X_train_t, y_train_t, X_val_t, y_val_t
    )
    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).squeeze(1).cpu().numpy()
        val_preds = (val_probs > 0.5).astype(int)
        y_val_np = y_val_t.long().cpu().numpy()
        val_auc = float(roc_auc_score(y_val_np, val_probs))
        val_f1 = float(f1_score(y_val_np, val_preds))

    final_metrics = {
        "train_loss": tr_loss,
        "val_loss": va_loss,
        "train_acc": tr_acc,
        "val_acc": va_acc,
        "val_roc_auc": val_auc,
        "val_f1": val_f1,
    }
    return model, history, final_metrics


def cross_validate_b2b_neuron(
    X_train,
    y_train,
    learning_rates,
    epochs: int = B2B_NEURON_PARAMS["epochs"],
    n_folds: int = 5,
    random_state: int = SEED,
):
    """Run StratifiedKFold cross-validation for B2BNeuron across learning rates."""
    lr_results = {}
    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    for lr in learning_rates:
        fold_val_accs, fold_train_accs, fold_val_loss, fold_train_loss = [], [], [], []
        for fold, (train_idx, val_idx) in enumerate(kf.split(X_train, y_train), 1):
            scaler = StandardScaler()
            X_tr_fold = scaler.fit_transform(X_train[train_idx])
            X_va_fold = scaler.transform(X_train[val_idx])

            print("\n" + "=" * 50)
            print(f"Starting Fold: {fold} for lr : {lr}")
            _, _, metrics = train_b2b_neuron(
                X_tr_fold, y_train[train_idx], X_va_fold, y_train[val_idx], lr=lr, epochs=epochs
            )
            tr_loss = metrics["train_loss"]
            va_loss = metrics["val_loss"]
            tr_acc = metrics["train_acc"]
            va_acc = metrics["val_acc"]
            print(
                f"train_loss : {tr_loss:.6f}\n"
                f"train_acc : {tr_acc:.4f}\n"
                f"val_loss : {va_loss:.6f}\n"
                f"val_acc : {va_acc:.4f}"
            )
            print("=" * 50)

            fold_val_accs.append(va_acc)
            fold_train_accs.append(tr_acc)
            fold_val_loss.append(va_loss)
            fold_train_loss.append(tr_loss)

        lr_results[lr] = {
            "mean_acc_Val": float(np.mean(fold_val_accs)),
            "std_acc_Val": float(np.std(fold_val_accs)),
            "mean_train_acc": float(np.mean(fold_train_accs)),
            "fold_accs": fold_val_accs,
            "fold_train_accs": fold_train_accs,
            "fold_val_loss": fold_val_loss,
            "fold_train_loss": fold_train_loss,
        }

    return lr_results
