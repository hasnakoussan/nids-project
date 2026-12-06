"""Tests phase 2 (R2) : chaine E1 de bout en bout sur un faux gold_sample."""
import csv
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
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
    make(4000, seed=1).to_csv(p, index=False)
    return str(p)


@pytest.fixture(scope="module")
def fake_gold_parquet(spark, fake_csv, tmp_path_factory):
    """Format attendu de R1 : cibles + split deja presents."""
    p = str(tmp_path_factory.mktemp("g") / "gold")
    df, _ = S.ensure_targets_and_split(S.load(spark, fake_csv), seed=42,
                                       allow_local_split=True)
    df.write.parquet(p)
    return p


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_e1_bin_csv_brut(spark, fake_csv, tmp_path):
    res = tmp_path / "r.csv"
    args = S.parse_args(["--input", fake_csv, "--dataset", "fake", "--task", "bin",
                         "--local-split",
                         "--results", str(res), "--confusion-dir", str(tmp_path)])
    out = S.run(args, spark)
    assert set(out) == {"train", "val"}                       # test jamais lu sans --final
    assert out["val"]["pr_auc"] > 0.5
    rows = _rows(res)
    assert list(rows[0]) == S.M.RESULT_COLUMNS
    assert {r["split"] for r in rows} == {"train", "val"}
    assert any(r["metric"] == "tpr_at_fpr_0.01" for r in rows)


def test_e1_fam_parquet_gold_et_final(spark, fake_gold_parquet, tmp_path):
    res = tmp_path / "r.csv"
    args = S.parse_args(["--input", fake_gold_parquet, "--dataset", "fake", "--task", "fam",
                         "--final", "--results", str(res), "--confusion-dir", str(tmp_path),
                         "--model-out", str(tmp_path / "model")])
    out = S.run(args, spark)
    assert set(out) == {"train", "val", "test"}
    assert 0 <= out["val"]["macro_f1"] <= 1
    assert (tmp_path / "cm_E1_logreg_fam_val.csv").exists()
    assert (tmp_path / "model").exists()


def test_drop_et_features(spark, fake_gold_parquet):
    df = spark.read.parquet(fake_gold_parquet)
    feats = S.feature_list(df)
    assert "IPV4_SRC_ADDR" not in feats and "y_bin" not in feats and len(feats) == 41
    feats2 = S.feature_list(df, drop=["L4_SRC_PORT", "L4_DST_PORT"])
    assert len(feats2) == 39
    with pytest.raises(ValueError):
        S.feature_list(df, drop=["PAS_UNE_COLONNE"])


def test_schema_split_invalide(spark, fake_gold_parquet):
    from pyspark.sql import functions as F
    df = spark.read.parquet(fake_gold_parquet).withColumn("split", F.lit("training"))
    with pytest.raises(ValueError):
        S.check_schema(df)


def test_class_weights(spark, fake_gold_parquet):
    df = S.add_class_weights(spark.read.parquet(fake_gold_parquet), "y_bin")
    w = {r["y_bin"]: r["w"] for r in df.filter("split='train'").select("y_bin", "w")
         .distinct().collect()}
    assert w[1] > 1 > w[0]


def test_e1_avec_features_yaml_du_projet(spark, fake_csv, tmp_path):
    """Avec conf/features.yaml : 35 variables du modele, split sur split_hash."""
    yaml = pytest.importorskip("yaml")
    conf_path = os.path.join(ROOT, "conf", "features.yaml")
    with open(conf_path) as f:
        conf = yaml.safe_load(f)
    args = S.parse_args(["--input", fake_csv, "--dataset", "fake", "--task", "bin",
                         "--features-file", conf_path, "--local-split",
                         "--results", str(tmp_path / "r.csv"),
                         "--confusion-dir", str(tmp_path)])
    df = S.load(spark, fake_csv)
    assert len(S.feature_list(df, conf_path)) == len(conf["features"])
    out = S.run(args, spark)
    assert set(out) == {"train", "val"} and out["val"]["n_rows"] > 0


def test_sans_split_officiel_erreur(spark, fake_csv, tmp_path):
    args = S.parse_args(["--input", fake_csv, "--dataset", "fake",
                         "--results", str(tmp_path / "r.csv")])
    with pytest.raises(ValueError, match="split-table"):
        S.run(args, spark)


def test_jointure_table_officielle(spark, fake_csv, tmp_path):
    """Donnees sans split + table row_id -> split : on retrouve exactement la table."""
    import pandas as pd
    from pyspark.sql import functions as F
    raw = pd.read_csv(fake_csv)
    raw.insert(0, "row_id", range(len(raw)))
    raw_path = str(tmp_path / "raw.csv")
    raw.to_csv(raw_path, index=False)
    df, _ = S.ensure_targets_and_split(S.load(spark, raw_path), seed=7,
                                       allow_local_split=True)
    table = str(tmp_path / "split_labels")
    df.select("row_id", "y_bin", "y_fam", "y_fam_id", "split").write.parquet(table)
    joined, added = S.ensure_targets_and_split(S.load(spark, raw_path), seed=42,
                                               split_table=table)
    assert added == ["split (table officielle)"]
    a = {r["row_id"]: r["split"] for r in df.select("row_id", "split").collect()}
    b = {r["row_id"]: r["split"] for r in joined.select("row_id", "split").collect()}
    assert a == b
    shifted = table + "_decale"                          # row_id decales d'une ligne
    spark.read.parquet(table).withColumn("row_id", F.col("row_id") + 1).write.parquet(shifted)
    with pytest.raises(ValueError):
        S.ensure_targets_and_split(S.load(spark, raw_path), seed=42, split_table=shifted)
