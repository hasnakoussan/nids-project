import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from eval import metrics as M


def test_confusion_and_f1():
    y = [0, 0, 1, 1, 2, 2]
    p = [0, 1, 1, 1, 2, 0]
    cm = M.confusion(y, p, 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert np.allclose(M.recall_per_class(cm), [0.5, 1.0, 0.5])
    assert abs(M.macro_f1(cm) - np.mean([0.5, 0.8, 2/3])) < 1e-9


def test_rare_class_never_found_counts_zero():
    cm = M.confusion([0, 0, 0, 1], [0, 0, 0, 0], 2)
    assert M.recall_per_class(cm)[1] == 0.0
    assert M.macro_f1(cm) < 0.7


def test_pr_auc_and_tpr():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([.1, .2, .3, .4, .9, .8])
    assert M.pr_auc(y, s) == 1.0
    assert M.tpr_at_fpr(y, s, 0.01) == 1.0


def test_save_result(tmp_path):
    f = str(tmp_path / "r.csv")
    M.save_result(f, "E1", "logreg", "gold_sample_v0", "val", "pr_auc", 0.9, 42, "abc")
    M.save_result(f, "E1", "logreg", "gold_sample_v0", "val", "macro_f1", 0.5, 42, "abc")
    lines = open(f).read().strip().splitlines()
    assert lines[0] == ",".join(M.RESULT_COLUMNS) and len(lines) == 3


def test_split():
    import importlib.util
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F
    spec = importlib.util.spec_from_file_location(
        "split04", os.path.join(os.path.dirname(__file__), "..", "src", "etl", "04_split.py"))
    sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
    spark = SparkSession.builder.master("local[2]").config(
        "spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4").getOrCreate()
    rng = np.random.default_rng(0)
    n = 50000
    rows = [(int(a), float(b), "Benign" if i % 20 else "Worms")
            for i, (a, b) in enumerate(zip(rng.integers(0, 10**6, n), rng.random(n)))]
    rows += rows[:500]  # 500 doublons
    df = spark.createDataFrame(rows, ["f1", "f2", "Attack"])
    out = sp.add_split(df, seed=42)
    assert out.count() == len(rows)
    share = {r["split"]: r["count"] / len(rows) for r in out.groupBy("split").count().collect()}
    assert abs(share["train"] - .6) < .02 and abs(share["val"] - .2) < .02 and abs(share["test"] - .2) < .02
    # un meme vecteur de variables -> un seul split
    multi = out.groupBy("f1", "f2").agg(F.countDistinct("split").alias("n")).filter("n > 1").count()
    assert multi == 0
    # deterministe
    again = sp.add_split(df, seed=42)
    assert out.join(again.withColumnRenamed("split", "s2"), ["f1", "f2", "Attack"]).filter("split != s2").count() == 0
    # la colonne cible n'entre pas dans le hachage
    assert "Attack" not in sp.feature_columns(df)
    spark.stop()
