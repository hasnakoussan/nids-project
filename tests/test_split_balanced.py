"""Tests du split par groupes stratifie (R2, phase 1bis)."""
import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")


def _sp():
    spec = importlib.util.spec_from_file_location(
        "split04", os.path.join(ROOT, "src", "etl", "04_split.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _stats():
    """Classe A : un groupe geant (30 %) + 200 petits ; classe B : un groupe a 70 %."""
    rows = [(1, "A", 3000)] + [(100 + i, "A", 35) for i in range(200)]
    rows += [(5000, "B", 700)] + [(6000 + i, "B", 10) for i in range(30)]
    rows += [(9000, "A", 5), (9000, "B", 2)]           # groupe mixte -> classe majoritaire A
    return pd.DataFrame(rows, columns=["grp", "classe", "n"])


def _pct(stats, mapping):
    m = stats.merge(mapping, on="grp")
    t = m.groupby(["classe", "split"])["n"].sum().unstack(fill_value=0)
    return (100 * t.div(t.sum(axis=1), axis=0))


@pytest.fixture(scope="module")
def sp():
    pytest.importorskip("pyspark")
    return _sp()


def test_proportions_proches_de_60_20_20(sp):
    st = _stats()
    pct = _pct(st, sp.assign_groups_balanced(st, seed=42))
    assert abs(pct.loc["A", "train"] - 60) < 3
    assert abs(pct.loc["A", "val"] - 20) < 3 and abs(pct.loc["A", "test"] - 20) < 3


def test_groupe_geant_va_en_train(sp):
    st = _stats()
    mp = sp.assign_groups_balanced(st, seed=42).set_index("grp")["split"]
    assert mp[5000] == "train"                          # 70 % de B : impossible a couper
    assert mp[1] == "train"


def test_chaque_groupe_un_seul_split_et_complet(sp):
    st = _stats()
    mp = sp.assign_groups_balanced(st, seed=42)
    assert mp["grp"].is_unique and set(mp["grp"]) == set(st["grp"])
    assert set(mp["split"]) <= {"train", "val", "test"}


def test_deterministe(sp):
    st = _stats()
    a = sp.assign_groups_balanced(st, seed=42).sort_values("grp").reset_index(drop=True)
    b = sp.assign_groups_balanced(st.sample(frac=1, random_state=0), seed=42) \
          .sort_values("grp").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)                 # ordre d'entree sans effet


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


def test_add_split_balanced_spark(spark, sp):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(400):                                # 400 groupes de tailles variees
        size = int(rng.integers(1, 30)) if i else 900   # + un groupe geant
        cls = "Benign" if i % 4 else "DoS"
        lab = 0 if cls == "Benign" else 1
        rows += [(float(i), float(i % 7), lab, cls)] * size
    df = spark.createDataFrame(rows, ["IN_BYTES", "OUT_BYTES", "Label", "Attack"])
    out = sp.add_split_balanced(sp.add_targets(df), seed=42, features=["IN_BYTES", "OUT_BYTES"])
    assert out.count() == df.count()                    # aucune ligne perdue
    assert out.filter("split IS NULL").count() == 0
    assert sp.overlap_count(out, ["IN_BYTES", "OUT_BYTES"]) == 0
    pdf = sp.split_report(out).toPandas().set_index("y_fam")
    pct = 100 * pdf.div(pdf.sum(axis=1), axis=0)
    assert abs(pct.loc["DoS", "train"] - 60) < 5 and abs(pct.loc["DoS", "test"] - 20) < 5
