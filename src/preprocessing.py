"""preprocessing.py (R3) - feature preprocessing for the anomaly detectors.

Treatments (each column gets at most one encoding):
  * numeric (default): optional zero_above clean-up, optional log1p,
    then standardisation (mu / sd fitted on training data) and clipping;
  * bits   : bitmask column -> n_bits columns of 0/1 (e.g. TCP flags);
  * onehot : frequent values learned on training data -> one 0/1 column per
             value + one "other" column (unseen or rare values);
  * ranges : numeric value -> one-hot of its bucket (e.g. port ranges).
0/1 columns are NOT standardised or clipped (a rare category would explode).

Output columns keep the order of `feature_names`; each input column expands
in place. `output_names` / `output_dim` describe the encoded matrix (this is
the Autoencoder input size).

Everything is fitted on the training data only (R3: Benign train) and saved
in a pickle-free .npz. Files written by the previous version (log only) still
load and give the same output.
"""
import json

import numpy as np
import yaml


class NIDSPreprocessor:
    def __init__(self, clip_value=10.0):
        if clip_value <= 0:
            raise ValueError("clip_value must be positive.")

        self.clip_value = float(clip_value)
        self.feature_names = None
        self.log_columns = None
        self.zero_above = {}
        self.bit_columns = {}
        self.onehot_vocab = {}
        self.range_columns = {}
        self.numeric_columns = None
        self.output_names = None
        self.mu = None
        self.sd = None

    # ------------------------------------------------------------ helpers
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

    @property
    def output_dim(self):
        return None if self.output_names is None else len(self.output_names)

    def _col(self, X, name):
        return X[:, self.feature_names.index(name)]

    def _numeric_block(self, X):
        """Numeric columns after zero_above and log1p (before scaling)."""
        cols = []
        for name in self.numeric_columns:
            v = self._col(X, name).copy()
            if name in self.zero_above:
                v[v > self.zero_above[name]] = 0.0
            if name in self.log_columns:
                if np.any(v < 0):
                    raise ValueError(
                        f"Column '{name}' contains negative values; "
                        "log1p cannot be applied."
                    )
                v = np.log1p(v)
            cols.append(v)
        return np.column_stack(cols) if cols else np.empty((len(X), 0), np.float32)

    def _encoded_columns(self, X, name):
        """0/1 columns for a bits / onehot / ranges column."""
        v = self._col(X, name)
        if name in self.bit_columns:
            ints = v.astype(np.int64)
            return (ints[:, None] >> np.arange(self.bit_columns[name])) & 1
        if name in self.onehot_vocab:
            vocab = np.asarray(self.onehot_vocab[name], dtype=np.float32)
            hot = v[:, None] == vocab[None, :]
            return np.column_stack([hot, ~hot.any(axis=1)])
        edges = np.asarray(self.range_columns[name], dtype=np.float32)
        bucket = np.digitize(v, edges)
        return bucket[:, None] == np.arange(len(edges) + 1)[None, :]

    def _build_output_names(self):
        names = []
        for name in self.feature_names:
            if name in self.bit_columns:
                names += [f"{name}_bit{i}" for i in range(self.bit_columns[name])]
            elif name in self.onehot_vocab:
                names += [f"{name}={v:g}" for v in self.onehot_vocab[name]]
                names.append(f"{name}=other")
            elif name in self.range_columns:
                e = self.range_columns[name]
                names += [f"{name}<{e[0]:g}"]
                names += [f"{name}[{a:g},{b:g})" for a, b in zip(e[:-1], e[1:])]
                names += [f"{name}>={e[-1]:g}"]
            else:
                names.append(name)
        return names

    # ------------------------------------------------------------ fit
    def fit(self, X_train, feature_names, log_columns=(), zero_above=None,
            bit_columns=None, onehot_columns=(), onehot_max_categories=20,
            onehot_min_count=100, range_columns=None):
        X = self._validate_input(X_train)

        self.feature_names = list(feature_names)
        self.log_columns = list(log_columns)
        self.zero_above = {k: float(v) for k, v in (zero_above or {}).items()}
        self.bit_columns = {k: int(v) for k, v in (bit_columns or {}).items()}
        self.range_columns = {k: [float(e) for e in v]
                              for k, v in (range_columns or {}).items()}
        onehot_columns = list(onehot_columns)

        if len(self.feature_names) != X.shape[1]:
            raise ValueError("Feature names do not match input dimensions.")

        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("Feature names must be unique.")

        configured = (list(self.log_columns) + list(self.zero_above)
                      + list(self.bit_columns) + onehot_columns + list(self.range_columns))
        unknown = set(configured) - set(self.feature_names)
        if unknown:
            raise ValueError(f"Unknown columns in preprocessing config: {sorted(unknown)}")

        encoded = list(self.bit_columns) + onehot_columns + list(self.range_columns)
        if len(encoded) != len(set(encoded)):
            raise ValueError("A column can have only one encoding (bits / onehot / ranges).")
        clash = (set(self.log_columns) | set(self.zero_above)) & set(encoded)
        if clash:
            raise ValueError(f"log1p / zero_above only apply to numeric columns: {sorted(clash)}")
        for name, n in self.bit_columns.items():
            if not 1 <= n <= 32:
                raise ValueError(f"{name}: n_bits must be between 1 and 32.")
            col_max = float(self._col(X, name).max())
            if col_max >= 2 ** n:
                raise ValueError(f"{name}: max value {col_max:g} needs more than {n} bits.")
        for name, edges in self.range_columns.items():
            if not edges or list(edges) != sorted(set(edges)):
                raise ValueError(f"{name}: range edges must be strictly increasing.")

        # One-hot vocabulary: frequent values of the TRAINING data only.
        self.onehot_vocab = {}
        for name in onehot_columns:
            values, counts = np.unique(self._col(X, name), return_counts=True)
            keep = counts >= onehot_min_count
            values, counts = values[keep], counts[keep]
            top = np.argsort(-counts, kind="stable")[:onehot_max_categories]
            self.onehot_vocab[name] = sorted(float(v) for v in values[top])

        self.numeric_columns = [c for c in self.feature_names if c not in set(encoded)]
        num = self._numeric_block(X)
        self.mu = np.mean(num, axis=0).astype(np.float32)
        self.sd = np.std(num, axis=0).astype(np.float32)

        # Avoid division by zero for constant features.
        self.sd[self.sd == 0] = 1.0

        self.output_names = self._build_output_names()
        return self

    @classmethod
    def from_config(cls, X_train, feature_names, config_path):
        """Fit with the treatments of a YAML config (conf/r3_preprocessing.yaml).

        Columns of the config that are not in `feature_names` are skipped, so
        ablation (dropping a feature) needs no config change. They are listed
        in `skipped_config_columns`.
        """
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        feats = set(feature_names)
        onehot = cfg.get("onehot", {}) or {}
        mentioned = (list(cfg.get("log1p", []) or []) + list(cfg.get("zero_above", {}) or {})
                     + list(cfg.get("bits", {}) or {}) + list(onehot.get("columns", []) or [])
                     + list(cfg.get("ranges", {}) or {}))
        prep = cls(clip_value=cfg.get("clip_value", 10.0))
        prep.fit(
            X_train, feature_names,
            log_columns=[c for c in cfg.get("log1p", []) or [] if c in feats],
            zero_above={k: v for k, v in (cfg.get("zero_above", {}) or {}).items() if k in feats},
            bit_columns={k: v for k, v in (cfg.get("bits", {}) or {}).items() if k in feats},
            onehot_columns=[c for c in onehot.get("columns", []) or [] if c in feats],
            onehot_max_categories=onehot.get("max_categories", 20),
            onehot_min_count=onehot.get("min_count", 100),
            range_columns={k: v for k, v in (cfg.get("ranges", {}) or {}).items() if k in feats},
        )
        prep.skipped_config_columns = sorted(set(mentioned) - feats)
        return prep

    # ------------------------------------------------------------ transform
    def transform(self, X, feature_names=None):
        if self.mu is None or self.sd is None:
            raise RuntimeError("Preprocessor has not been fitted.")

        X = self._validate_input(X)

        if X.shape[1] != len(self.feature_names):
            raise ValueError("Input feature count does not match.")

        if feature_names is not None:
            if list(feature_names) != self.feature_names:
                raise ValueError("Feature order does not match training schema.")

        num = self._numeric_block(X)
        num = np.clip((num - self.mu) / self.sd, -self.clip_value, self.clip_value)
        num_index = {c: i for i, c in enumerate(self.numeric_columns)}

        blocks = []
        for name in self.feature_names:
            if name in num_index:
                blocks.append(num[:, [num_index[name]]])
            else:
                blocks.append(self._encoded_columns(X, name))
        return np.column_stack(blocks).astype(np.float32)

    def fit_transform(self, X_train, feature_names, log_columns=(), **kwargs):
        self.fit(X_train, feature_names, log_columns, **kwargs)
        return self.transform(X_train, feature_names)

    # ------------------------------------------------------------ save / load
    def save(self, path):
        if self.mu is None:
            raise RuntimeError("Preprocessor has not been fitted.")

        config = {"zero_above": self.zero_above, "bit_columns": self.bit_columns,
                  "onehot_vocab": self.onehot_vocab, "range_columns": self.range_columns,
                  "numeric_columns": self.numeric_columns, "output_names": self.output_names}
        np.savez_compressed(
            path,
            feature_names=np.asarray(self.feature_names, dtype=str),
            log_columns=np.asarray(self.log_columns, dtype=str),
            mu=self.mu,
            sd=self.sd,
            clip_value=np.array(self.clip_value),
            config_json=np.array(json.dumps(config)),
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
            config = json.loads(str(data["config_json"])) if "config_json" in data else {}

        # Files from the previous version (log only) have no config_json.
        preprocessor.zero_above = config.get("zero_above", {})
        preprocessor.bit_columns = config.get("bit_columns", {})
        preprocessor.onehot_vocab = config.get("onehot_vocab", {})
        preprocessor.range_columns = config.get("range_columns", {})
        preprocessor.numeric_columns = config.get("numeric_columns",
                                                  list(preprocessor.feature_names))
        preprocessor.output_names = config.get("output_names") or \
            preprocessor._build_output_names()
        return preprocessor
