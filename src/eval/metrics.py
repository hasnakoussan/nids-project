"""metrics.py (R2) - metriques communes R2/R3/R4.

Ne dependent que de numpy et scikit-learn. Les scores sont des scores
d'attaque (plus haut = plus suspect) ; y_true binaire = 1 pour Attack.

CONVENTION DE SEUIL (commune R2/R3) : Attack si score > seuil (strict).
Avec un seuil au quantile q du score Benign de val, cela garantit un FPR
<= 1 - q sur val, meme quand de nombreux flux identiques ont le meme score.
"""
import csv
import os
import subprocess

import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)

RESULT_COLUMNS = ["experiment", "model", "dataset", "split",
                  "metric", "value", "seed", "git_commit"]


# ---------- metriques binaires (a partir d'un score) ----------
def pr_auc(y_true, score):
    """Aire sous la courbe precision-rappel (average precision)."""
    return float(average_precision_score(y_true, score))


def roc_auc(y_true, score):
    """Aire sous la courbe ROC."""
    return float(roc_auc_score(y_true, score))


def tpr_at_fpr(y_true, score, fpr):
    """Meilleur TPR atteignable avec un taux de faux positifs <= `fpr`.
    Pas d'interpolation : on lit un vrai point de la courbe ROC."""
    f, t, _ = roc_curve(y_true, score)
    return float(t[f <= fpr].max())


# ---------- metriques binaires (a partir d'une prediction 0/1) ----------
def binary_prf(y_true, y_pred):
    """(precision, rappel, F1) de la classe Attack (1). 0 si non defini.
    Ce n'est PAS macro_f1(k=2), qui moyenne Benign et Attack."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], average=None, zero_division=0)
    return float(p[0]), float(r[0]), float(f[0])


def predict_at_threshold(score, threshold):
    """Prediction 0/1 selon la convention commune : Attack si score > threshold."""
    return (np.asarray(score) > threshold).astype(int)


def prf_at_threshold(y_true, score, threshold):
    """binary_prf en predisant Attack quand score > threshold (strict)."""
    return binary_prf(y_true, predict_at_threshold(score, threshold))


def detection_rate_per_family(y_fam, y_pred_bin, classes=None):
    """{famille: part de flux predits Attack}. Pour une famille d'attaque
    c'est le taux de detection ; pour Benign c'est le taux de faux positifs.
    Sert aux detecteurs binaires (IF, AE) : pas besoin d'un modele multiclasse."""
    fam = np.asarray(y_fam)
    pred = np.asarray(y_pred_bin)
    names = list(classes) if classes is not None else list(dict.fromkeys(fam.tolist()))
    return {c: (float(pred[fam == c].mean()) if (fam == c).any() else float("nan"))
            for c in names}


# ---------- metriques multi-classes ----------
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


# ---------- ecriture des resultats ----------
def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


def save_result(path, experiment, model, dataset, split, metric, value,
                seed, git_commit=None):
    """Ajoute UNE ligne au CSV de resultats (cree l'en-tete si besoin).
    A appeler UNIQUEMENT depuis le driver Spark, jamais dans mapInPandas /
    une UDF : plusieurs processus qui ajoutent au meme CSV le corrompent."""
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
