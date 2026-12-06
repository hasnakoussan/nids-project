"""train_r3.py (R3) - train and evaluate the anomaly detectors on real data.

Pipeline (all fits on Benign train only):
    data_loader  -> 4 partitions (train_benign, val_benign, val_attack, test)
    preprocessing (conf/r3_preprocessing.yaml) fitted on train_benign
    Isolation Forest + Autoencoder trained on train_benign
      (AE early stopping on val_benign)
    thresholds = 99.9 / 99 / 95 % quantiles of val_benign scores
    metrics on val  = val_benign (y=0) + val_attack (y=1)   <- ablation / choices
    metrics on test = only with --final (read ONCE, at the very end)

Artifacts go to --out-dir (never overwritten): preprocessing.npz, iso.pkl,
ae.npz, run.json (features, thresholds, versions, input hashes, metrics).
Metrics are appended to --results with metrics.save_result (driver only).

Examples:
  # quick check on a subsample of train (minutes)
  python -m src.train_r3 --csv ~/nids-work/data/NF-UNSW-NB15-v2.csv \
      --split ~/nids-work/data/split_labels_v1.parquet \
      --out-dir ~/nids-work/models/r3_quick --max-train-rows 200000 --ae-epochs 5
  # ablation: also drop the ports
  python -m src.train_r3 ... --drop L4_SRC_PORT,L4_DST_PORT --out-dir ~/nids-work/models/r3_noports
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

from src import data_loader as DL
from src.eval import metrics as M
from src.models.anomaly_ae import AutoencoderDetector
from src.models.anomaly_if import IsolationForestDetector
from src.preprocessing import NIDSPreprocessor

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CLASSES = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
           "DoS", "Analysis", "Backdoor", "Shellcode", "Worms"]
FPR_POINTS = [0.001, 0.01, 0.05]
THRESHOLD_KEYS = {"threshold_99_9": "q99.9", "threshold_99": "q99", "threshold_95": "q95"}


def sha256_of(path, chunk=1 << 20):
    """SHA-256 of a file (or of every file of a Parquet folder, in name order)."""
    h = hashlib.sha256()
    files = ([os.path.join(path, f) for f in sorted(os.listdir(path))]
             if os.path.isdir(path) else [path])
    for f in files:
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(chunk), b""):
                h.update(block)
    return h.hexdigest()


def evaluate(scores_benign, scores_attack, attack_family, thresholds, benign_family="Benign"):
    """Binary metrics with Benign = 0, Attack = 1 (R2's metrics.py, score > threshold)."""
    y = np.r_[np.zeros(len(scores_benign), int), np.ones(len(scores_attack), int)]
    s = np.r_[scores_benign, scores_attack]
    fam = np.r_[np.full(len(scores_benign), benign_family, dtype=object), attack_family]
    out = {"pr_auc": M.pr_auc(y, s), "roc_auc": M.roc_auc(y, s),
           "attack_rate": float(y.mean())}
    for f in FPR_POINTS:
        out[f"tpr_at_fpr_{f:g}"] = M.tpr_at_fpr(y, s, f)
    for key, short in THRESHOLD_KEYS.items():
        p, r, f1 = M.prf_at_threshold(y, s, thresholds[key])
        out.update({f"precision_{short}": p, f"recall_{short}": r, f"f1_{short}": f1})
        pred = M.predict_at_threshold(s, thresholds[key])
        for c, rate in M.detection_rate_per_family(fam, pred, CLASSES).items():
            if not np.isnan(rate):
                name = "fpr" if c == benign_family else f"detect_{c}"
                out[f"{name}_{short}"] = rate
    return out


def subsample(X, max_rows, seed):
    if max_rows is None or len(X) <= max_rows:
        return X
    idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
    return X[np.sort(idx)]


def run(args):
    t0 = time.time()
    if os.path.exists(args.out_dir):
        raise FileExistsError(f"{args.out_dir} already exists: choose a new --out-dir "
                              "(artifacts are never overwritten).")
    drop = tuple(c for c in (args.drop or "").split(",") if c)

    # 1. Data -------------------------------------------------------------
    if args.allow_split_hash_drop:
        print("[R3] WARNING --allow-split-hash-drop : diagnostic run only, flows that "
              "differ only on the dropped split_hash variables may cross partitions.")
    data = DL.load_r3_data(args.csv, args.split, args.features_file,
                           exclude=DL.R3_EXCLUDED + drop,
                           enforce_split_hash=not args.allow_split_hash_drop)
    feats = data.features
    print(f"[R3] {len(feats)} features ; partitions : {data.counts}")
    X_train = subsample(data.train_benign, args.max_train_rows, args.seed)
    if len(X_train) < len(data.train_benign):
        print(f"[R3] train subsampled : {len(X_train):,} / {len(data.train_benign):,} rows")

    # 2. Preprocessing (fit on Benign train only) -------------------------
    prep = NIDSPreprocessor.from_config(X_train, feats, args.prep_config)
    Z_train = prep.transform(X_train, feats)
    Z_val_b = prep.transform(data.val_benign, feats)
    Z_val_a = prep.transform(data.val_attack, feats)
    print(f"[R3] preprocessing : {len(feats)} -> {prep.output_dim} columns")

    # 3. Models -----------------------------------------------------------
    t = time.time()
    iso = IsolationForestDetector(n_estimators=args.if_trees, random_state=args.seed)
    iso.fit(Z_train)
    print(f"[R3] Isolation Forest trained in {time.time() - t:.0f} s")

    t = time.time()
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass
    ae = AutoencoderDetector(prep.output_dim, learning_rate=args.ae_lr)
    ae.fit(Z_train, epochs=args.ae_epochs, batch_size=args.batch_size,
           validation_data=Z_val_b, patience=args.patience)
    print(f"[R3] Autoencoder trained in {time.time() - t:.0f} s")

    # 4. Thresholds on Benign validation only -----------------------------
    models = {"if": iso, "ae": ae}
    thresholds, scores_val = {}, {}
    for name, m in models.items():
        thresholds[name] = {k: float(v) for k, v in m.calibrate_thresholds(Z_val_b).items()}
        scores_val[name] = (np.asarray(m.score(Z_val_b)), np.asarray(m.score(Z_val_a)))

    # 5. Evaluation on val (always) and test (--final only) ---------------
    results = {"val": {}}
    for name in models:
        results["val"][name] = evaluate(*scores_val[name], data.val_attack_family,
                                        thresholds[name])
    if args.final:
        print("[R3] --final : evaluating TEST (to be done once, at the very end)")
        Z_test = prep.transform(data.test, feats)
        benign, attack = data.test_y_bin == 0, data.test_y_bin == 1
        results["test"] = {}
        for name, m in models.items():
            s = np.asarray(m.score(Z_test))
            results["test"][name] = evaluate(s[benign], s[attack],
                                             data.test_y_fam[attack], thresholds[name])

    # 6. Save artifacts + results -----------------------------------------
    os.makedirs(args.out_dir)
    prep.save(os.path.join(args.out_dir, "preprocessing.npz"))
    iso.save(os.path.join(args.out_dir, "iso.pkl"))
    ae.save(os.path.join(args.out_dir, "ae.npz"))

    for split, per_model in results.items():
        for name, mets in per_model.items():
            for metric, value in mets.items():
                M.save_result(args.results, args.experiment, f"{name}_r3", args.dataset,
                              split, metric, value, args.seed)

    versions = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("sklearn", "torch", "pandas"):
        try:
            versions[mod] = __import__(mod).__version__
        except ImportError:
            pass
    run_info = {
        "experiment": args.experiment, "dataset": args.dataset, "seed": args.seed,
        "features": feats, "dropped_for_ablation": list(drop),
        "split_hash_rule_relaxed": bool(args.allow_split_hash_drop),
        "input_dim": len(feats), "output_dim": prep.output_dim,
        "output_names": prep.output_names, "thresholds": thresholds,
        "counts": data.counts, "train_rows_used": int(len(X_train)),
        "params": {"if_trees": args.if_trees, "ae_epochs": args.ae_epochs,
                   "batch_size": args.batch_size, "patience": args.patience,
                   "ae_lr": args.ae_lr},
        "inputs": {"csv": os.path.abspath(args.csv), "split": os.path.abspath(args.split),
                   "csv_sha256": None if args.skip_hash else sha256_of(args.csv),
                   "split_sha256": None if args.skip_hash else sha256_of(args.split)},
        "versions": versions, "git_commit": M._git_commit(),
        "final_test_evaluated": bool(args.final), "metrics": results,
        "duration_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.out_dir, "run.json"), "w") as f:
        json.dump(run_info, f, indent=2)

    print("\n[R3] Validation (Benign val vs Attack val) :")
    for name, mets in results["val"].items():
        print(f"  {name.upper()}  PR-AUC={mets['pr_auc']:.4f}  ROC-AUC={mets['roc_auc']:.4f}  "
              f"TPR@1%FPR={mets['tpr_at_fpr_0.01']:.4f}  "
              f"recall@q99={mets['recall_q99']:.4f}  precision@q99={mets['precision_q99']:.4f}")
    print(f"[R3] artifacts : {args.out_dir} ; results : {args.results} "
          f"({run_info['duration_s']:.0f} s)")
    return run_info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R3 - train IF + AE on Benign, evaluate on val")
    p.add_argument("--csv", required=True, help="flows CSV (R1)")
    p.add_argument("--split", required=True, help="split table (R2, --labels-only)")
    p.add_argument("--out-dir", required=True, help="new folder for the artifacts")
    p.add_argument("--features-file", default=os.path.join(ROOT, "conf", "features.yaml"))
    p.add_argument("--prep-config", default=os.path.join(ROOT, "conf", "r3_preprocessing.yaml"))
    p.add_argument("--drop", help="extra features to drop, comma-separated (ablation)")
    p.add_argument("--allow-split-hash-drop", action="store_true",
                   help="DIAGNOSTIC ONLY: allow --drop of split_hash variables (e.g. TTL)")
    p.add_argument("--experiment", default="R3-E1")
    p.add_argument("--dataset", default="split_v1")
    p.add_argument("--results", default=os.path.join(ROOT, "results", "results_r3.csv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-rows", type=int, help="subsample Benign train (quick runs)")
    p.add_argument("--if-trees", type=int, default=200)
    p.add_argument("--ae-epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--ae-lr", type=float, default=0.001)
    p.add_argument("--skip-hash", action="store_true", help="do not hash the inputs")
    p.add_argument("--final", action="store_true",
                   help="also evaluate TEST - only once, at the very end")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args(sys.argv[1:]))
