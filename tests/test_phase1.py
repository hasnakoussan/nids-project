import importlib.util
import os
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval import metrics as M  # noqa: E402


def _load_split():
    spec = importlib.util.spec_from_file_location(
        "split04", os.path.join(ROOT, "src", "etl", "04_split.py"))
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    return sp


@pytest.fixture(scope="module")
def spark():
    pytest.importorskip("pyspark")
    from pyspark.sql import SparkSession
    s = SparkSession.builder.master("local[2]").config(
        "spark.ui.enabled", "false").config("spark.sql.shuffle.partitions", "4").config(
        "spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1").config(
        "spark.eventLog.enabled", "false").config("spark.hadoop.fs.defaultFS", "file:///").getOrCreate()
    yield s
    s.stop()


# ---------------- metriques ----------------
def test_confusion_and_f1():
    cm = M.confusion([0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 0], 3)
    assert cm.tolist() == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    assert np.allclose(M.recall_per_class(cm), [0.5, 1.0, 0.5])
    assert abs(M.macro_f1(cm) - np.mean([0.5, 0.8, 2 / 3])) < 1e-9


def test_rare_class_never_found_counts_zero():
    cm = M.confusion([0, 0, 0, 1], [0, 0, 0, 0], 2)
    assert M.recall_per_class(cm)[1] == 0.0
    assert M.macro_f1(cm) < 0.7


def test_pr_roc_perfect():
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([.1, .2, .3, .4, .9, .8])
    assert M.pr_auc(y, s) == 1.0 and M.roc_auc(y, s) == 1.0
    assert M.tpr_at_fpr(y, s, 0.01) == 1.0


def test_tpr_at_fpr_not_separable():
    # courbe ROC : (0,.5) (.25,.5) (.25,.75) (.5,.75) (.5,1) (1,1)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([.1, .2, .6, .7, .5, .65, .8, .9])
    assert M.tpr_at_fpr(y, s, 0.0) == 0.5
    assert M.tpr_at_fpr(y, s, 0.25) == 0.75   # point sur une marche : le meilleur TPR
    assert M.tpr_at_fpr(y, s, 0.30) == 0.75
    assert M.tpr_at_fpr(y, s, 0.50) == 1.0
    assert abs(M.roc_auc(y, s) - 0.8125) < 1e-9


def test_binary_prf_is_not_macro():
    y, p = [0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 1, 0]
    prec, rec, f1 = M.binary_prf(y, p)
    assert (prec, rec) == (0.5, 0.5) and abs(f1 - 0.5) < 1e-9
    assert M.binary_prf([0, 0], [0, 0]) == (0.0, 0.0, 0.0)
    pr = M.prf_at_threshold(y, [.1, .2, .3, .6, .9, .4], 0.5)
    assert pr == M.binary_prf(y, [0, 0, 0, 1, 1, 0])


def test_seuil_strict_avec_scores_egaux():
    # 3 Benign et 2 Attack au meme score 0.7 (flux identiques) : seuil = 0.7
    y = np.array([0, 0, 0, 0, 1, 1, 1])
    s = np.array([.1, .7, .7, .7, .7, .7, .9])
    assert M.predict_at_threshold(s, 0.7).tolist() == [0, 0, 0, 0, 0, 0, 1]
    prec, rec, _ = M.prf_at_threshold(y, s, 0.7)
    assert (prec, rec) == (1.0, 1 / 3)
    # seuil au quantile du Benign : FPR <= 1 - q garanti avec ">"
    q = np.quantile(s[y == 0], 0.75)
    assert M.predict_at_threshold(s[y == 0], q).mean() <= 0.25


def test_detection_rate_per_family():
    fam = ["Benign", "Benign", "Benign", "Benign", "DoS", "DoS", "Worms"]
    pred = [0, 0, 0, 1, 1, 0, 0]
    r = M.detection_rate_per_family(fam, pred, classes=["Benign", "DoS", "Worms", "Fuzzers"])
    assert r["Benign"] == 0.25 and r["DoS"] == 0.5 and r["Worms"] == 0.0
    assert np.isnan(r["Fuzzers"])


def test_save_result(tmp_path):
    f = str(tmp_path / "r.csv")
    M.save_result(f, "E1", "logreg", "gold_sample_v0", "val", "pr_auc", 0.9, 42, "abc")
    M.save_result(f, "E1", "logreg", "gold_sample_v0", "val", "macro_f1", 0.5, 42, "abc")
    lines = open(f).read().strip().splitlines()
    assert lines[0] == ",".join(M.RESULT_COLUMNS) and len(lines) == 3


# ---------------- mapping ----------------
def test_mapping_yaml_coherent_with_code():
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("pyspark")
    with open(os.path.join(ROOT, "conf", "mapping_familles.yaml")) as f:
        m = yaml.safe_load(f)
    assert len(m["classes"]) == 10
    assert m["classes"] == _load_split().CLASSES
    assert set(m["counts"]) == set(m["classes"])
    assert sum(m["counts"].values()) == 2390275
    assert set(m["rare_classes"]) <= set(m["classes"])


# ---------------- split ----------------
def _data(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    cls = ["Benign"] * 30000 + ["Exploits"] * 20000 + ["Worms"] * 10000
    rows = [(int(a), float(b), c) for a, b, c in
            zip(rng.integers(0, 10**7, n), rng.random(n), cls)]
    return rows


def test_split_proportions_global_et_par_classe(spark):
    sp = _load_split()
    rows = _data()
    df = spark.createDataFrame(rows, ["f1", "f2", "Attack"])
    out = sp.add_split(df, seed=42)
    assert out.count() == len(rows)
    pdf = out.toPandas()
    for cls, g in pdf.groupby("Attack"):
        share = g["split"].value_counts(normalize=True)
        assert abs(share["train"] - .6) < .03, cls
        assert abs(share["val"] - .2) < .03, cls
        assert abs(share["test"] - .2) < .03, cls
    assert set(pdf["split"]) == {"train", "val", "test"}


def test_doublons_meme_features_label_different_meme_split(spark):
    sp = _load_split()
    base = _data(5000)
    rows = base + [(a, b, "DoS") for a, b, _ in base[:2000]]  # memes features, autre label
    df = spark.createDataFrame(rows, ["f1", "f2", "Attack"])
    out = sp.add_split(df, seed=42).toPandas()
    n = out.groupby(["f1", "f2"])["split"].nunique()
    assert (n == 1).all()


def test_parametre_features_ignore_colonne_parasite(spark):
    sp = _load_split()
    base = _data(5000)
    rows = [(a, b, c, i) for i, (a, b, c) in enumerate(base)]
    rows += [(a, b, c, 10**6 + i) for i, (a, b, c) in enumerate(base[:2000])]  # index different
    df = spark.createDataFrame(rows, ["f1", "f2", "Attack", "idx_parasite"])
    # par defaut idx_parasite entre dans le hachage -> les doublons se separent (le piege de R3)
    bad = sp.add_split(df, 42).toPandas().groupby(["f1", "f2"])["split"].nunique()
    assert (bad > 1).any()
    # avec features=... explicite -> plus de fuite
    ok = sp.add_split(df, 42, features=["f1", "f2"]).toPandas().groupby(["f1", "f2"])["split"].nunique()
    assert (ok == 1).all()
    with pytest.raises(ValueError):
        sp.add_split(df, 42, features=["f1", "inconnue"])


def test_split_stable_selon_le_type(spark):
    sp = _load_split()
    rows = [(i, i * 2, "Benign") for i in range(3000)]
    d_int = spark.createDataFrame(rows, ["a", "b", "Attack"])
    d_dbl = spark.createDataFrame([(float(a), float(b), c) for a, b, c in rows], ["a", "b", "Attack"])
    d_str = spark.createDataFrame([(str(a), str(b), c) for a, b, c in rows], ["a", "b", "Attack"])
    s = [sp.add_split(d, 42).toPandas() for d in (d_int, d_dbl, d_str)]
    key = lambda p: p.assign(k=p["a"].astype(float)).sort_values("k")["split"].tolist()
    assert key(s[0]) == key(s[1]) == key(s[2])


def test_split_deterministe_et_graine(spark):
    sp = _load_split()
    df = spark.createDataFrame(_data(8000), ["f1", "f2", "Attack"])
    a = sp.add_split(df, 42).toPandas().sort_values(["f1", "f2"])["split"].tolist()
    b = sp.add_split(df, 42).toPandas().sort_values(["f1", "f2"])["split"].tolist()
    c = sp.add_split(df, 7).toPandas().sort_values(["f1", "f2"])["split"].tolist()
    assert a == b and a != c


def test_targets(spark):
    sp = _load_split()
    df = spark.createDataFrame(
        [(0, "Benign"), (1, "Worms"), (1, " Exploits "), (1, "Inconnue")], ["Label", "Attack"])
    out = sp.add_targets(df).toPandas()
    assert out["y_bin"].tolist() == [0, 1, 1, 1]
    assert out["y_fam"].tolist()[:3] == ["Benign", "Worms", "Exploits"]
    assert out["y_fam_id"].tolist()[:3] == [0, 9, 1]
    assert out["y_fam_id"].isna().tolist() == [False, False, False, True]
    with pytest.raises(ValueError):
        sp.check_targets(sp.add_targets(df))
    ok = spark.createDataFrame([(0, "Benign"), (1, "DoS")], ["Label", "Attack"])
    sp.check_targets(sp.add_targets(ok))
    bad = spark.createDataFrame([(1, "Benign")], ["Label", "Attack"])
    with pytest.raises(ValueError):
        sp.check_targets(sp.add_targets(bad))


def test_row_id_exclu_du_hachage_par_defaut(spark):
    sp = _load_split()
    base = _data(3000)
    rows = [(a, b, c, i) for i, (a, b, c) in enumerate(base)]
    rows += [(a, b, c, 10**6 + i) for i, (a, b, c) in enumerate(base[:1000])]
    df = spark.createDataFrame(rows, ["f1", "f2", "Attack", "row_id"])
    assert "row_id" not in sp.feature_columns(df)
    n = sp.add_split(df, 42).toPandas().groupby(["f1", "f2"])["split"].nunique()
    assert (n == 1).all()


def test_features_file_cle_split_hash(tmp_path):
    yaml = pytest.importorskip("yaml")
    pytest.importorskip("pyspark")
    sp = _load_split()
    f = tmp_path / "features.yaml"
    f.write_text("features: [a, b, c]\nsplit_hash: [a, b]\n")
    assert sp._load_features_file(str(f)) == ("split_hash", ["a", "b"])
    g = tmp_path / "f2.yaml"
    g.write_text("features: [a, b, c]\n")
    assert sp._load_features_file(str(g)) == ("features", ["a", "b", "c"])


def test_group_report(spark):
    sp = _load_split()
    rows = [(1, 1.0, "Worms")] * 5 + [(2, 2.0, "Worms")] + [(i, 0.5, "Benign") for i in range(10, 30)]
    df = spark.createDataFrame(rows, ["f1", "f2", "y_fam"])
    r = {x["y_fam"]: (x["rows"], x["groups"])
         for x in sp.group_report(df, features=["f1", "f2"]).collect()}
    assert r["Worms"] == (6, 2) and r["Benign"] == (20, 20)


def test_read_csv_row_id_entier(spark, tmp_path):
    sp = _load_split()
    f = tmp_path / "x.csv"
    f.write_text("row_id,IPV4_SRC_ADDR,IN_BYTES,Label,Attack\n"
                 "12345678901,1.2.3.4,10,0,Benign\n")
    df = sp.read_csv(spark, str(f))
    t = dict(df.dtypes)
    assert t["row_id"] == "bigint" and t["IN_BYTES"] == "double"
    assert t["Label"] == "int" and t["IPV4_SRC_ADDR"] == "string"
    assert df.first()["row_id"] == 12345678901
