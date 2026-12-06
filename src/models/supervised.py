"""supervised.py (R2) - modeles supervises Spark MLlib, de bout en bout.

Phase 2 : regression logistique (E1). Les phases 3-4 ajoutent RF / GBT /
un-contre-tous et les strategies de desequilibre dans ce meme fichier.

Chaine : lecture -> cibles + split (si absents) -> controles de schema ->
log1p + standardisation -> modele -> scores -> metriques (metrics.py) ->
lignes dans le CSV de resultats.

Regle : le split `test` n'est evalue qu'avec --final (lecture unique a la fin).

Exemples :
  python src/models/supervised.py --local --input data/gold_sample_v0 \
      --features-file conf/features.yaml --dataset gold_sample_v0 --task bin
  python src/models/supervised.py --local --input data/gold_sample_v0 \
      --features-file conf/features.yaml --dataset gold_sample_v0 --task fam
"""
import argparse
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from eval import metrics as M  # noqa: E402


def _load_split_module():
    spec = importlib.util.spec_from_file_location(
        "split04", os.path.join(ROOT, "src", "etl", "04_split.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SP = _load_split_module()
CLASSES = SP.CLASSES
FPR_POINTS = [0.001, 0.01, 0.05]          # memes points que R3 (0,1 %, 1 %, 5 %)
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- donnees
def load(spark, path):
    """Parquet (dossier) ou CSV (schema explicite de 04_split)."""
    if path.endswith(".csv"):
        return SP.read_csv(spark, path)
    return spark.read.parquet(path)


def ensure_targets_and_split(df, seed, split_features=None):
    """Ajoute y_bin / y_fam / y_fam_id / split seulement s'ils manquent
    (gold_sample de R1 = deja presents ; CSV brut = a calculer)."""
    added = []
    if not {"y_bin", "y_fam", "y_fam_id"} <= set(df.columns):
        df = SP.add_targets(df)
        added.append("cibles")
    if "split" not in df.columns:
        df = SP.add_split(df, seed=seed, features=split_features)
        added.append("split")
    return df, added


def check_schema(df):
    """Controles du contrat. Leve une erreur bloquante, renvoie des avertissements."""
    from pyspark.sql import functions as F
    missing = [c for c in ("y_bin", "y_fam", "y_fam_id", "split") if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes du contrat absentes : {missing}")
    SP.check_targets(df)
    bad = df.filter(~F.col("split").isin(*SPLITS) | F.col("split").isNull()).count()
    if bad:
        raise ValueError(f"{bad} lignes avec split hors de {SPLITS}")
    warnings = []
    counts = {(r["y_fam"], r["split"]): r["count"]
              for r in df.groupBy("y_fam", "split").count().collect()}
    for s in ("train", "val"):
        absent = [c for c in CLASSES if counts.get((c, s), 0) == 0]
        if absent:
            warnings.append(f"classes absentes de {s} : {absent}")
    return warnings, counts


def feature_list(df, features_file=None, drop=()):
    """Variables du modele : cle `features` du YAML si fourni, sinon toutes les
    colonnes numeriques hors cibles et hors IP (texte). `drop` = ablation."""
    if features_file:
        import yaml
        with open(features_file) as f:
            feats = list(yaml.safe_load(f)["features"])
    else:
        num = {"double", "float", "int", "bigint", "smallint", "tinyint", "decimal"}
        feats = [c for c, t in df.dtypes
                 if c not in SP.NON_FEATURE_COLS and c not in SP.STRING_COLS
                 and t.split("(")[0] in num]
    unknown = [c for c in drop if c not in feats]
    if unknown:
        raise ValueError(f"--drop : variables inconnues {unknown}")
    feats = [c for c in feats if c not in set(drop)]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        raise ValueError(f"Variables absentes des donnees : {missing}")
    return feats


def add_log_features(df, feats):
    """log1p(max(x, 0)) sur chaque variable -> colonnes f_<nom>. Les volumes et
    durees sont tres asymetriques (93 % de durees nulles) : utile pour la LR."""
    from pyspark.sql import functions as F
    cols = [F.log1p(F.greatest(F.col(c).cast("double"), F.lit(0.0))).alias("f_" + c)
            for c in feats]
    keep = [c for c in df.columns if not c.startswith("f_")]
    return df.select(*keep, *cols), ["f_" + c for c in feats]


def add_class_weights(df, label_col):
    """Poids 'balanced' calcules sur train : w_c = n / (k * n_c)."""
    from pyspark.sql import functions as F
    cnt = {r[label_col]: r["count"] for r in
           df.filter(F.col("split") == "train").groupBy(label_col).count().collect()}
    n, k = sum(cnt.values()), len(cnt)
    w = F.create_map(*[x for c, nc in cnt.items() for x in (F.lit(c), F.lit(n / (k * nc)))])
    return df.withColumn("w", w[F.col(label_col)])


# ---------------------------------------------------------------- modeles
def make_estimator(model, task, seed, weight_col=None, params=None):
    from pyspark.ml.classification import LogisticRegression
    params = params or {}
    label = "y_bin" if task == "bin" else "y_fam_id"
    if model == "logreg":
        est = LogisticRegression(
            featuresCol="features", labelCol=label,
            family="binomial" if task == "bin" else "multinomial",
            maxIter=params.get("maxIter", 100), regParam=params.get("regParam", 1e-3),
            elasticNetParam=params.get("elasticNetParam", 0.0), standardization=False)
    else:
        raise ValueError(f"modele inconnu : {model} (phase 3 : rf, gbt, ovr_gbt)")
    if weight_col:
        est.setWeightCol(weight_col)
    return est


def build_pipeline(feat_cols, estimator):
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    return Pipeline(stages=[
        VectorAssembler(inputCols=feat_cols, outputCol="raw_features", handleInvalid="error"),
        StandardScaler(inputCol="raw_features", outputCol="features",
                       withMean=True, withStd=True),
        estimator])


# ---------------------------------------------------------------- evaluation
def predictions_to_numpy(pred, task):
    """Rapatrie au driver : vraies classes + score Attack (bin) ou classe predite."""
    from pyspark.ml.functions import vector_to_array
    from pyspark.sql import functions as F
    cols = [F.col("y_bin"), F.col("y_fam"), F.col("y_fam_id").cast("int"),
            F.col("prediction").cast("int").alias("pred")]
    if task == "bin":
        cols.append(vector_to_array("probability")[1].alias("score"))
    pdf = pred.select(*cols).toPandas()
    return {c: pdf[c].to_numpy() for c in pdf.columns}


def binary_metrics(d, threshold=0.5):
    y, s = d["y_bin"], d["score"]
    out = {}
    if 0 < y.sum() < len(y):
        out["pr_auc"] = M.pr_auc(y, s)
        out["roc_auc"] = M.roc_auc(y, s)
        for f in FPR_POINTS:
            out[f"tpr_at_fpr_{f:g}"] = M.tpr_at_fpr(y, s, f)
    p, r, f1 = M.prf_at_threshold(y, s, threshold)
    out.update(precision=p, recall=r, f1=f1)
    pred = M.predict_at_threshold(s, threshold)        # convention commune : score > seuil
    for fam, rate in M.detection_rate_per_family(d["y_fam"], pred, CLASSES).items():
        if not np.isnan(rate):
            out[f"{'fpr' if fam == 'Benign' else 'detect'}_{fam}"] = rate
    return out


def multiclass_metrics(d):
    cm = M.confusion(d["y_fam_id"], d["pred"], len(CLASSES))
    out = {"macro_f1": M.macro_f1(cm),
           "accuracy": float(np.trace(cm) / cm.sum())}
    for c, r in zip(CLASSES, M.recall_per_class(cm)):
        if not np.isnan(r):
            out[f"recall_{c}"] = float(r)
    return out, cm


# ---------------------------------------------------------------- main
def run(args, spark):
    df = load(spark, args.input)
    split_feats = None
    if args.features_file:                       # split sur split_hash si present
        import yaml
        with open(args.features_file) as f:
            split_feats = yaml.safe_load(f).get("split_hash")
    df, added = ensure_targets_and_split(df, args.seed, split_feats)
    if added:
        print(f"[E] ajoute par 04_split : {added}")
    warnings, counts = check_schema(df)
    for w in warnings:
        print(f"[E] ATTENTION {w}")

    feats = feature_list(df, args.features_file,
                         [c for c in (args.drop or "").split(",") if c])
    print(f"[E] {len(feats)} variables : {feats}")
    df, feat_cols = add_log_features(df, feats)

    label = "y_bin" if args.task == "bin" else "y_fam_id"
    weight_col = None
    if args.class_weight:
        df, weight_col = add_class_weights(df, label), "w"

    train = df.filter("split = 'train'").cache()
    est = make_estimator(args.model, args.task, args.seed, weight_col)
    model = build_pipeline(feat_cols, est).fit(train)

    eval_splits = ["train", "val"] + (["test"] if args.final else [])
    model_name = args.model + ("_cw" if args.class_weight else "")
    results = {}
    for s in eval_splits:
        d = predictions_to_numpy(model.transform(df.filter(f"split = '{s}'")), args.task)
        if args.task == "bin":
            mets = binary_metrics(d, args.threshold)
        else:
            mets, cm = multiclass_metrics(d)
            if args.confusion_dir:
                os.makedirs(args.confusion_dir, exist_ok=True)
                np.savetxt(os.path.join(args.confusion_dir,
                           f"cm_{args.experiment}_{model_name}_{args.task}_{s}.csv"),
                           cm, fmt="%d", delimiter=",", header=",".join(CLASSES))
        mets["n_rows"] = len(d["y_bin"])
        results[s] = mets
        for m, v in mets.items():
            M.save_result(args.results, args.experiment, f"{model_name}_{args.task}",
                          args.dataset, s, m, v, args.seed)
        main_m = "pr_auc" if args.task == "bin" else "macro_f1"
        print(f"[E] {s:5s} n={mets['n_rows']:>8d}  {main_m}={mets.get(main_m, float('nan')):.4f}")

    if args.model_out:
        model.write().save(args.model_out)        # echoue si le dossier existe : jamais ecrase
        print(f"[E] modele sauvegarde : {args.model_out}")
    train.unpersist()
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R2 - modeles supervises")
    p.add_argument("--input", required=True, help="dossier Parquet ou fichier .csv")
    p.add_argument("--dataset", required=True, help="nom de la livraison (ex. gold_sample_v0)")
    p.add_argument("--experiment", default="E1")
    p.add_argument("--model", default="logreg", choices=["logreg"])
    p.add_argument("--task", default="bin", choices=["bin", "fam"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-file", help="YAML avec une cle `features:`")
    p.add_argument("--drop", help="variables a retirer, separees par des virgules (ablation)")
    p.add_argument("--class-weight", action="store_true", help="poids 'balanced' (phase 4)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--final", action="store_true", help="evalue aussi `test` (une seule fois !)")
    p.add_argument("--results", default=os.path.join(ROOT, "results", "results_r2.csv"))
    p.add_argument("--confusion-dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--model-out", help="dossier de sauvegarde du PipelineModel")
    p.add_argument("--local", action="store_true",
                   help="Spark local (hors cluster) : ignore driver.host=master et HDFS")
    return p.parse_args(argv)


def main(argv=None):
    from pyspark.sql import SparkSession
    args = parse_args(argv)
    b = (SparkSession.builder.appName(f"R2-{args.experiment}-{args.model}")
         .config("spark.sql.shuffle.partitions", "8")
         .config("spark.ui.showConsoleProgress", "false"))
    if args.local:
        b = (b.master("local[*]").config("spark.driver.memory", "4g")
             .config("spark.driver.host", "127.0.0.1")
             .config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.eventLog.enabled", "false")
             .config("spark.hadoop.fs.defaultFS", "file:///"))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        run(args, spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
