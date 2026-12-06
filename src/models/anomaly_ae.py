import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class Autoencoder(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 48),
            nn.ReLU(),
            nn.Linear(48, 24),
            nn.ReLU(),
            nn.Linear(24, 12)
        )

        self.decoder = nn.Sequential(
            nn.Linear(12, 24),
            nn.ReLU(),
            nn.Linear(24, 48),
            nn.ReLU(),
            nn.Linear(48, input_dim)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class AutoencoderDetector:

    def __init__(self, input_dim, learning_rate=0.001):
        if input_dim <= 0:
            raise ValueError("input_dim must be positive.")

        self.input_dim = input_dim
        self.device = torch.device("cpu")
        self.model = Autoencoder(input_dim).to(self.device)

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.criterion = nn.MSELoss()
        self.thresholds = None

    def _validate_input(self, X):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0:
            raise ValueError("X cannot be empty.")

        if X.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, got {X.shape[1]}."
            )

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        return X

    def fit(
        self,
        X,
        epochs=50,
        batch_size=128,
        validation_data=None,
        patience=5
    ):
        X = self._validate_input(X)

        if epochs <= 0 or batch_size <= 0 or patience <= 0:
            raise ValueError("epochs, batch_size and patience must be positive.")

        if validation_data is not None:
            validation_data = self._validate_input(validation_data)

        tensor_X = torch.tensor(X, dtype=torch.float32)

        loader = DataLoader(
            TensorDataset(tensor_X),
            batch_size=batch_size,
            shuffle=True
        )

        best_loss = float("inf")
        best_weights = None
        wait = 0

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0.0

            for (batch,) in loader:
                batch = batch.to(self.device)

                self.optimizer.zero_grad()
                reconstructed = self.model(batch)
                loss = self.criterion(reconstructed, batch)

                loss.backward()
                self.optimizer.step()

                total_loss += loss.item() * len(batch)

            train_loss = total_loss / len(tensor_X)

            if validation_data is not None:
                val_loss = self._validation_loss(validation_data)
            else:
                val_loss = train_loss

            print(
                f"Epoch {epoch + 1}/{epochs} "
                f"- train_loss: {train_loss:.6f} "
                f"- val_loss: {val_loss:.6f}"
            )

            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                wait = 0
            else:
                wait += 1

            if wait >= patience:
                print("Early stopping.")
                break

        if best_weights is not None:
            self.model.load_state_dict(best_weights)

        return self

    def _validation_loss(self, X):
        X = self._validate_input(X)
        tensor_X = torch.tensor(X, dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():
            reconstructed = self.model(tensor_X)
            loss = self.criterion(reconstructed, tensor_X)

        return loss.item()

    def score(self, X):
        X = self._validate_input(X)
        tensor_X = torch.tensor(X, dtype=torch.float32)

        self.model.eval()

        with torch.no_grad():
            reconstructed = self.model(tensor_X)
            errors = torch.mean(
                (tensor_X - reconstructed) ** 2,
                dim=1
            )

        return errors.cpu().numpy()

    def calibrate_thresholds(self, X_normal_validation):
        scores = self.score(X_normal_validation)

        self.thresholds = {
            "threshold_99_9": float(np.quantile(scores, 0.999)),
            "threshold_99": float(np.quantile(scores, 0.99)),
            "threshold_95": float(np.quantile(scores, 0.95))
        }

        return self.thresholds

    def predict(self, X, threshold):
        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite.")

        return (self.score(X) > threshold).astype(int)

    def save(self, path):
        weights = {
            key: value.detach().cpu().numpy()
            for key, value in self.model.state_dict().items()
        }

        np.savez(
            path,
            input_dim=np.array(self.input_dim),
            thresholds=np.array(
                self.thresholds or {},
                dtype=object
            ),
            **weights
        )

    def load(self, path):
        with np.load(path, allow_pickle=True) as checkpoint:
            saved_dim = int(checkpoint["input_dim"])

            if saved_dim != self.input_dim:
                raise ValueError(
                    f"Checkpoint expects {saved_dim} features, "
                    f"but model expects {self.input_dim}."
                )

            weights = {
                key: torch.tensor(
                    checkpoint[key],
                    dtype=torch.float32
                )
                for key in self.model.state_dict()
            }

            self.thresholds = checkpoint["thresholds"].item()

        self.model.load_state_dict(weights)
        self.model.eval()

        return self
