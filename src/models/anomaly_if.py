import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted


class IsolationForestDetector:

    def __init__(self, n_estimators=200, random_state=42):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
        )

    @staticmethod
    def _validate_input(X):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        return X

    def fit(self, X):
        X = self._validate_input(X)
        self.model.fit(X)
        return self

    def score(self, X):
        X = self._validate_input(X)
        check_is_fitted(self.model)

        if X.shape[1] != self.model.n_features_in_:
            raise ValueError("Input feature count does not match trained model.")

        return -self.model.decision_function(X)

    def predict(self, X, threshold):
        if not np.isfinite(threshold):
            raise ValueError("Threshold must be finite.")

        return (self.score(X) > threshold).astype(int)

    def calibrate_thresholds(self, X_normal_validation):
        scores = self.score(X_normal_validation)

        return {
            "threshold_99_9": float(np.quantile(scores, 0.999)),
            "threshold_99": float(np.quantile(scores, 0.99)),
            "threshold_95": float(np.quantile(scores, 0.95))
        }

    def save(self, path):
        joblib.dump(self.model, path)

    def load(self, path):
        self.model = joblib.load(path)
        check_is_fitted(self.model)
        return self
