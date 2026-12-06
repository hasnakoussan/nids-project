"""Tests phase 3 (R2) : RF, GBT, GBT un-contre-tous, grille sur val."""
import csv
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from models import supervised as S  # noqa: E402
from make_fake_gold import make  # noqa: E402

PETIT = "numTrees=10,maxDepth=4"          # modeles minuscules : tests rapides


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
    make(3000, seed=3).to_csv(p, index=False)
    return str(p)


def _args(fake_csv, tmp_path, *extra):
    return S.parse_args(["--input", fake_csv, "--dataset", "fake", "--experiment", "E2",
                         "--local-split",
                         "--results", str(tmp_path / "r.csv"),
                         "--confusion-dir", str(tmp_path), *extra])


def _rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def test_parse_params_et_grille():
    assert S.parse_params("numTrees=50,maxDepth=8,stepSize=0.1") == \
        {"numTrees": 50, "maxDepth": 8, "stepSize": 0.1}
    g = S.parse_grid("numTrees=10,20;maxDepth=3,5")
    assert len(g) == 4 and {"numTrees": 20, "maxDepth": 3} in g
    assert S.parse_grid(None) == [{}]
    assert S.params_tag({"maxDepth": 5, "numTrees": 10}) == "maxDepth=5,numTrees=10"


def test_rf_binaire(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "rf", "--task", "bin",
                      "--params", PETIT), spark)
    assert set(out) == {"train", "val"} and out["val"]["pr_auc"] > 0.5
    assert "fit_seconds" in out["train"]
    models = {r["model"] for r in _rows(tmp_path / "r.csv")}
    assert models == {"rf_bin[maxDepth=4,numTrees=10]"}


def test_rf_multiclasses(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "rf", "--task", "fam",
                      "--params", PETIT), spark)
    assert 0 <= out["val"]["macro_f1"] <= 1
    assert (tmp_path / "cm_E2_rf_fam_maxDepth4_numTrees10_val.csv").exists()


def test_gbt_binaire(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "gbt", "--task", "bin",
                      "--params", "maxIter=5,maxDepth=3"), spark)
    assert out["val"]["pr_auc"] > 0.5


def test_ovr_gbt_multiclasses(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "ovr_gbt", "--task", "fam",
                      "--params", "maxIter=3,maxDepth=3"), spark)
    assert 0 <= out["val"]["macro_f1"] <= 1
    assert "recall_Benign" in out["val"]


def test_mauvaises_combinaisons(spark, fake_csv, tmp_path):
    with pytest.raises(ValueError):
        S.make_estimator("gbt", "fam", 42)
    with pytest.raises(ValueError):
        S.make_estimator("ovr_gbt", "bin", 42)
    with pytest.raises(ValueError):                       # pas de regard sur test en reglant
        S.run(_args(fake_csv, tmp_path, "--model", "rf", "--grid", "numTrees=5", "--final"), spark)


def test_grille_sur_val_uniquement(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "rf", "--task", "bin",
                      "--grid", "numTrees=5,10;maxDepth=3"), spark)
    assert len(out["grid"]) == 2 and out["best"]["maxDepth"] == 3
    rows = _rows(tmp_path / "r.csv")
    assert {r["split"] for r in rows} == {"val"}          # jamais train/test pendant le reglage
    assert len({r["model"] for r in rows}) == 2


def test_poids_de_classes_rf(spark, fake_csv, tmp_path):
    out = S.run(_args(fake_csv, tmp_path, "--model", "rf", "--task", "bin",
                      "--params", PETIT, "--class-weight"), spark)
    assert out["val"]["pr_auc"] > 0.5
    assert {r["model"] for r in _rows(tmp_path / "r.csv")} == {"rf_cw_bin[maxDepth=4,numTrees=10]"}
