"""metrics.py (R2) - metriques communes R2/R3/R4.

Ne dependent que de numpy et scikit-learn. Les scores sont des scores
d'attaque (plus haut = plus suspect) ; y_true binaire = 1 pour Attack.
"""
import csv
import os
import subprocess

import numpy as np
from sklearn.metrics import average_precision_score, roc_curve

RESULT_COLUMNS = ["experiment", "model", "dataset", "split",
                  "metric", "value", "seed", "git_commit"]


def pr_auc(y_true, score):
    """Aire sous la courbe precision-rappel (average precision)."""
    return float(average_precision_score(y_true, score))


def tpr_at_fpr(y_true, score, fpr):
    """Taux de detection (TPR) au taux de faux positifs `fpr` (ex. 0.001)."""
    f, t, _ = roc_curve(y_true, score)
    return float(np.interp(fpr, f, t))


def confusion(y_true, y_pred, k):
    """Matrice k x k : lignes = vraie classe, colonnes = classe predite (ids 0..k-1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def recall_per_class(cm):
    """Rappel de chaque classe (NaN si la classe n'a aucun exemple)."""
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(axis=1)
    return np.divide(np.diag(cm), support,
                     out=np.full(len(cm), np.nan), where=support > 0)


def macro_f1(cm):
    """F1 moyen sur les classes presentes (au moins un vrai ou un predit).
    Une classe presente mais jamais trouvee compte pour 0 : Worms ne se cache pas."""
    cm = np.asarray(cm, dtype=float)
    tp = np.diag(cm)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    present = (support + predicted) > 0
    denom = support + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(cm)), where=denom > 0)
    return float(f1[present].mean())


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def save_result(path, experiment, model, dataset, split, metric, value,
                seed, git_commit=None):
    """Ajoute UNE ligne au CSV de resultats (cree l'en-tete si besoin)."""
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(RESULT_COLUMNS)
        w.writerow([experiment, model, dataset, split, metric,
                    float(value), seed, git_commit or _git_commit()])
