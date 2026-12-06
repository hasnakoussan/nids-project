"""Tests phase 5 (R2) : ablation, modele a une variable, doublons entre splits."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(__file__))
from models import leakage as L  # noqa: E402
from make_fake_gold import make  # noqa: E402

PETIT = "numTrees=5,maxDepth=3"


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
def leaky_csv(tmp_path_factory):
    """Faux jeu ou DNS_QUERY_TYPE recopie l'etiquette : une fuite volontaire."""
    df = make(3000, seed=9)
    df["DNS_QUERY_TYPE"] = df["Label"] * 7
    p = tmp_path_factory.mktemp("d") / "leaky.csv"
    df.to_csv(p, index=False)
    return str(p)


def _args(path, tmp_path, *extra):
    return L.parse_args(["--input", path, "--dataset", "fake", "--local-split",
                         "--params", PETIT, "--results", str(tmp_path / "r.csv"),
                         "--confusion-dir", str(tmp_path), *extra])


def test_parse_groups():
    assert L.parse_groups("a=X,Y;b=Z") == {"a": ["X", "Y"], "b": ["Z"]}
    assert "ports" in L.parse_groups(None)


def test_doublons_zero(spark, leaky_csv, tmp_path):
    out = L.run_all(_args(leaky_csv, tmp_path, "--tests", "doublons"), spark)
    assert set(out["verdict"]) == {"OK"} and (out["value"] == 0).all()


def test_une_variable_detecte_la_fuite(spark, leaky_csv, tmp_path):
    out = L.run_all(_args(leaky_csv, tmp_path, "--tests", "une_var",
                          "--single-features", "DNS_QUERY_TYPE,MIN_TTL"), spark)
    top = out.iloc[0]
    assert top["retire"] == "DNS_QUERY_TYPE" and top["verdict"] == "SUSPECT"
    assert out.set_index("retire").loc["MIN_TTL", "verdict"] == ""


def test_ablation_reference_et_groupes(spark, leaky_csv, tmp_path):
    out = L.run_all(_args(leaky_csv, tmp_path, "--tests", "ablation",
                          "--groups", "fuite=DNS_QUERY_TYPE;absent=PAS_LA"), spark)
    assert list(out["retire"]) == ["(reference)", "fuite"]       # groupe absent ignore
    assert out.iloc[0]["delta"] == 0.0
    models = set(pd.read_csv(tmp_path / "r.csv")["model"])
    assert any("{abl:-fuite}" in m for m in models)
