"""Tests phase 4 (R2) : sous-echantillonnage et strategies x graines."""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from models import imbalance as I  # noqa: E402
from models import supervised as S  # noqa: E402
from make_fake_gold import make  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    s = (SparkSession.builder.master("local[2]").config("spark.ui.enabled", "false")
         .config("spark.sql.shuffle.partitions", "4")
         .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
         .config("spark.eventLog.enabled", "false").config("spark.hadoop.fs.defaultFS", "file:///")
         .getOrCreate())
    yield s
    s.stop()


@pytest.fixture(scope="module")
def fake_csv(tmp_path_factory):
    p = tmp_path_factory.mktemp("d") / "fake.csv"
    make(3000, seed=5).to_csv(p, index=False)
    return str(p)


def _counts(df):
    return {(r["split"], r["y_bin"]): r["count"]
            for r in df.groupBy("split", "y_bin").count().collect()}


def test_undersample_ne_touche_que_le_benign_du_train(spark, fake_csv):
    df, _ = S.ensure_targets_and_split(S.load(spark, fake_csv), seed=42, allow_local_split=True)
    before, after = _counts(df), _counts(S.undersample_benign(df, 0.2, seed=1))
    assert after[("train", 1)] == before[("train", 1)]          # attaques intactes
    for s in ("val", "test"):                                    # val / test intacts
        assert after[(s, 0)] == before[(s, 0)] and after[(s, 1)] == before[(s, 1)]
    ratio = after[("train", 0)] / before[("train", 0)]
    assert 0.12 < ratio < 0.28                                   # ~20 % du Benign du train
    with pytest.raises(ValueError):
        S.undersample_benign(df, 0, seed=1)


def test_split_local_independant_de_la_graine_du_modele(spark, fake_csv, tmp_path):
    def splits(seed):
        a = S.parse_args(["--input", fake_csv, "--dataset", "f", "--local-split",
                          "--seed", str(seed)])
        df, _, _ = S.prepare(a, spark)
        return {r["y_fam"] + str(r["split"]): r["count"]
                for r in df.groupBy("y_fam", "split").count().collect()}
    assert splits(1) == splits(2)                                # --seed ne change pas le split


def test_strategies_x_graines(spark, fake_csv, tmp_path):
    args = I.parse_args(["--input", fake_csv, "--dataset", "fake", "--local-split",
                         "--model", "rf", "--task", "fam", "--params", "numTrees=5,maxDepth=3",
                         "--seeds", "1,2", "--undersample", "0.3",
                         "--results", str(tmp_path / "r.csv"),
                         "--confusion-dir", str(tmp_path)])
    raw, summary = I.run_all(args, spark)
    assert set(raw["strategie"]) == {"aucune", "poids", "sous_ech"}
    assert set(raw["graine"]) == {1, 2}
    mf = summary[summary["metric"] == "macro_f1"]
    assert len(mf) == 3 and (mf["n"] == 2).all()
    table = I.format_table(summary, "fam")
    assert list(table.index) == ["aucune", "poids", "sous_ech"] and "±" in table.iloc[0, 0]
    models = set(__import__("pandas").read_csv(tmp_path / "r.csv")["model"])
    assert any("_cw_" in m for m in models) and any("_us0.3_" in m for m in models)


def test_seuil_calibre_sur_val(spark, fake_csv, tmp_path):
    args = S.parse_args(["--input", fake_csv, "--dataset", "f", "--local-split",
                         "--model", "rf", "--task", "bin", "--params", "numTrees=10,maxDepth=4",
                         "--fpr-target", "0.05", "--final",
                         "--results", str(tmp_path / "r.csv")])
    out = S.run(args, spark)
    thr = out["val"]["threshold_cal"]
    assert thr == out["test"]["threshold_cal"] == out["train"]["threshold_cal"]  # un seul seuil
    assert out["val"]["fpr_Benign_cal"] <= 0.05 + 1e-9                          # garanti sur val
    assert "recall_cal" in out["test"] and "detect_DoS_cal" in out["val"]


def test_split_present_doit_concorder_avec_la_table(spark, fake_csv, tmp_path):
    import pandas as pd
    from pyspark.sql import functions as F
    raw = pd.read_csv(fake_csv)
    raw.insert(0, "row_id", range(len(raw)))
    raw_path = str(tmp_path / "raw.csv")
    raw.to_csv(raw_path, index=False)
    df, _ = S.ensure_targets_and_split(S.load(spark, raw_path), seed=42, allow_local_split=True)
    table = str(tmp_path / "tab")
    df.select("row_id", "y_bin", "y_fam", "y_fam_id", "split").write.parquet(table)
    gold = str(tmp_path / "gold")
    df.write.parquet(gold)
    _, added = S.ensure_targets_and_split(spark.read.parquet(gold), 42, split_table=table)
    assert "split verifie = table officielle" in added
    obsolete = str(tmp_path / "gold_obsolete")                    # split change pour row_id 0
    flip = F.when(F.col("split") == "train", "test").otherwise("train")
    df.withColumn("split", F.when(F.col("row_id") == 0, flip).otherwise(F.col("split"))) \
      .write.parquet(obsolete)
    with pytest.raises(ValueError, match="differe"):
        S.ensure_targets_and_split(spark.read.parquet(obsolete), 42, split_table=table)
