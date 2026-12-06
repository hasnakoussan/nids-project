import numpy as np

from src.preprocessing import NIDSPreprocessor
from src.models.anomaly_if import IsolationForestDetector
from src.models.anomaly_ae import AutoencoderDetector


class AnomalyScorer:

    def __init__(
        self,
        isolation_forest_path,
        autoencoder_path,
        preprocessing_path,
        input_dim,
        if_threshold,
        ae_threshold
    ):
        # input_dim = number of RAW features given to score_batch.
        self.input_dim = input_dim
        self.if_threshold = float(if_threshold)
        self.ae_threshold = float(ae_threshold)

        if not np.isfinite(self.if_threshold):
            raise ValueError("IF threshold must be finite.")

        if not np.isfinite(self.ae_threshold):
            raise ValueError("AE threshold must be finite.")

        # Load shared preprocessing parameters.
        self.preprocessor = NIDSPreprocessor.load(preprocessing_path)

        if len(self.preprocessor.feature_names) != input_dim:
            raise ValueError("Preprocessing feature count does not match.")

        # Size of the ENCODED matrix (= Autoencoder input). Equal to input_dim
        # when no column is one-hot / bit encoded.
        self.model_dim = self.preprocessor.output_dim

        # Load trained Isolation Forest.
        self.if_detector = IsolationForestDetector()
        self.if_detector.load(isolation_forest_path)

        # Load trained Autoencoder.
        self.ae_detector = AutoencoderDetector(self.model_dim)
        self.ae_detector.load(autoencoder_path)

    def score_batch(self, X, feature_names=None):
        X = np.asarray(X, dtype=np.float32)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")

        if X.shape[0] == 0:
            raise ValueError("X cannot be empty.")

        if X.shape[1] != self.input_dim:
            raise ValueError("Input feature count does not match.")

        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values.")

        # Apply exactly the same preprocessing used during training.
        X_processed = self.preprocessor.transform(
            X,
            feature_names=feature_names
        )

        # Calculate anomaly scores.
        if_scores = self.if_detector.score(X_processed)
        ae_scores = self.ae_detector.score(X_processed)

        # Convert scores into binary predictions.
        if_predictions = (
            if_scores > self.if_threshold
        ).astype(int)

        ae_predictions = (
            ae_scores > self.ae_threshold
        ).astype(int)

        return {
            "if_score": if_scores,
            "ae_score": ae_scores,
            "if_prediction": if_predictions,
            "ae_prediction": ae_predictions
        }
