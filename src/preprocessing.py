import numpy as np


class NIDSPreprocessor:
    def __init__(self, clip_value=10.0):
        if clip_value <= 0:
            raise ValueError("clip_value must be positive.")

        self.clip_value = float(clip_value)
        self.feature_names = None
        self.log_columns = None
        self.mu = None
        self.sd = None

    @staticmethod
    def _validate_input(X):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X cannot be empty.")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        return X.copy()

    def _apply_log(self, X):
        X = X.copy()

        for column in self.log_columns:
            index = self.feature_names.index(column)

            if np.any(X[:, index] < 0):
                raise ValueError(
                    f"Column '{column}' contains negative values; "
                    "log1p cannot be applied."
                )

            X[:, index] = np.log1p(X[:, index])

        return X

    def fit(self, X_train, feature_names, log_columns=()):
        X = self._validate_input(X_train)

        self.feature_names = list(feature_names)
        self.log_columns = list(log_columns)

        if len(self.feature_names) != X.shape[1]:
            raise ValueError("Feature names do not match input dimensions.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Feature names must be unique.")

        unknown = set(self.log_columns) - set(self.feature_names)
        if unknown:
            raise ValueError(f"Unknown log columns: {unknown}")

        X = self._apply_log(X)

        self.mu = np.mean(X, axis=0)
        self.sd = np.std(X, axis=0)

        # Avoid division by zero for constant features.
        self.sd[self.sd == 0] = 1.0

        return self

    def transform(self, X, feature_names=None):
        if self.mu is None or self.sd is None:
            raise RuntimeError("Preprocessor has not been fitted.")

        X = self._validate_input(X)

        if X.shape[1] != len(self.feature_names):
            raise ValueError("Input feature count does not match.")

        if feature_names is not None:
            if list(feature_names) != self.feature_names:
                raise ValueError("Feature order does not match training schema.")

        X = self._apply_log(X)
        X = (X - self.mu) / self.sd

        return np.clip(X, -self.clip_value, self.clip_value).astype(
            np.float32
        )

    def fit_transform(self, X_train, feature_names, log_columns=()):
        self.fit(X_train, feature_names, log_columns)
        return self.transform(X_train, feature_names)

    def save(self, path):
        if self.mu is None:
            raise RuntimeError("Preprocessor has not been fitted.")

        np.savez_compressed(
            path,
            feature_names=np.asarray(self.feature_names, dtype=str),
            log_columns=np.asarray(self.log_columns, dtype=str),
            mu=self.mu,
            sd=self.sd,
            clip_value=np.array(self.clip_value)
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            preprocessor = cls(
                clip_value=float(data["clip_value"])
            )

            preprocessor.feature_names = data["feature_names"].tolist()
            preprocessor.log_columns = data["log_columns"].tolist()
            preprocessor.mu = data["mu"].astype(np.float32)
            preprocessor.sd = data["sd"].astype(np.float32)

        return preprocessor
