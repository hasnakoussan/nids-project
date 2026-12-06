"""supervised.py (R2) - modeles supervises Spark MLlib, de bout en bout.

Modeles : logreg (E1), rf (Random Forest), gbt (GBT, binaire seulement),
ovr_gbt (GBT un-contre-tous, multi-classes seulement).

Chaine : lecture -> cibles + split (si absents) -> controles de schema ->
log1p + standardisation -> modele -> scores -> metriques (metrics.py) ->
lignes dans le CSV de resultats.

Regles :
  - le split `test` n'est evalue qu'avec --final (lecture unique a la fin) ;
  - --grid regle les hyperparametres sur `val` UNIQUEMENT (interdit avec --final) ;
    on relance ensuite le meilleur reglage avec --params ... --final.

Exemples :
  python src/models/supervised.py --local --input data/gold_sample_v0 \
      --features-file conf/features.yaml --dataset gold_sample_v0 --task bin
  python src/models/supervised.py --local --input data/gold_sample_v0 \
      --features-file conf/features.yaml --dataset gold_sample_v0 --task fam
  # phase 3 : grille sur val, puis lecture unique du test avec le meilleur reglage
  python src/models/supervised.py --local --input <rf_train_balanced_v1> \
      --features-file conf/features.yaml --dataset rf_train_balanced_v1 \
      --experiment E2 --model rf --task bin --grid "numTrees=50,100;maxDepth=8,12"
  python src/models/supervised.py ... --model rf --task bin \
      --params "numTrees=100,maxDepth=12" --final --model-out <dossier>
"""
import argparse
import importlib.util
import itertools
import os
import sys
import time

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
MODELS = ["logreg", "rf", "gbt", "ovr_gbt"]
INT_PARAMS = {"maxIter", "numTrees", "maxDepth", "maxBins", "minInstancesPerNode", "seed"}


# ---------------------------------------------------------------- donnees
def load(spark, path):
    """Parquet (dossier) ou CSV (schema explicite de 04_split)."""
    if path.endswith(".csv"):
        return SP.read_csv(spark, path)
    return spark.read.parquet(path)


def join_split_table(df, split_table_path):
    """Jointure 1-1 sur row_id avec la table officielle (split_labels_v1.parquet).
    Controle anti-decalage : y_bin == Label et y_fam == Attack si presents."""
    from pyspark.sql import functions as F
    if "row_id" not in df.columns:
        raise ValueError("--split-table demande une colonne row_id dans les donnees")
    spark = df.sparkSession
    tab = spark.read.parquet(split_table_path).select("row_id", "y_bin", "y_fam",
                                                      "y_fam_id", "split")
    base = df.drop("y_bin", "y_fam", "y_fam_id", "split")
    out = base.join(tab, "row_id", "left")
    n_in, n_missing = df.count(), out.filter(F.col("split").isNull()).count()
    if n_missing:
        raise ValueError(f"{n_missing} lignes sans split dans {split_table_path}")
    if out.count() != n_in:
        raise ValueError("row_id en double dans la table de split")
    checks = []
    if "Label" in out.columns:
        checks.append(F.col("Label").cast("int") != F.col("y_bin"))
    if "Attack" in out.columns:
        checks.append(F.trim(F.col("Attack").cast("string")) != F.col("y_fam"))
    for c in checks:
        if out.filter(c).count():
            raise ValueError("Label/Attack differents de y_bin/y_fam : row_id decales")
    return out


def check_split_agrees(df, split_table_path):
    """Les donnees ont deja un split : il doit etre IDENTIQUE a la table officielle
    (une livraison avec un split obsolete serait sinon invisible)."""
    from pyspark.sql import functions as F
    if "row_id" not in df.columns:
        raise ValueError("Verification du split impossible : pas de colonne row_id")
    tab = (df.sparkSession.read.parquet(split_table_path)
             .select("row_id", F.col("split").alias("_split_off")))
    bad = (df.select("row_id", "split").join(tab, "row_id", "left")
             .filter(F.col("_split_off").isNull() | (F.col("split") != F.col("_split_off")))
             .count())
    if bad:
        raise ValueError(f"{bad} lignes dont le split differe de la table officielle "
                         f"{split_table_path} : livraison a refaire avec split_v1")


def ensure_targets_and_split(df, seed, split_features=None, split_table=None,
                             allow_local_split=False):
    """Cibles + split. Ordre de priorite pour le split :
      1. colonne `split` deja presente (livraisons de R1) ;
      2. --split-table : jointure sur row_id avec la table OFFICIELLE (split_v1) ;
      3. --local-split : split calcule ici (add_split_balanced), UNIQUEMENT pour
         les tests / faux jeux : jamais pour un resultat a rapporter.
    Sinon : erreur, pour que R2 et R3 soient toujours evalues sur les memes lignes."""
    added = []
    if "split" in df.columns and split_table:
        check_split_agrees(df, split_table)
        added.append("split verifie = table officielle")
    if "split" not in df.columns and split_table:
        df = join_split_table(df, split_table)
        added.append("split (table officielle)")
    if not {"y_bin", "y_fam", "y_fam_id"} <= set(df.columns):
        df = SP.add_targets(df)
        added.append("cibles")
    if "split" not in df.columns:
        if not allow_local_split:
            raise ValueError(
                "Pas de colonne split : utiliser --split-table "
                "R2/split_v1/split_labels_v1.parquet (split officiel). "
                "--local-split est reserve aux tests sur faux jeux.")
        df = SP.add_split_balanced(df, seed=seed, features=split_features)
        added.append("split LOCAL (tests uniquement, ne pas rapporter)")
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


def undersample_benign(df, frac, seed):
    """Garde une fraction `frac` du Benign du TRAIN (tirage avec la graine).
    Les attaques du train, val et test ne sont jamais touches."""
    from pyspark.sql import functions as F
    if not 0 < frac <= 1:
        raise ValueError("--undersample doit etre dans ]0, 1]")
    keep = ((F.col("split") != "train") | (F.col("y_bin") == 1)
            | (F.rand(seed) < F.lit(frac)))
    return df.filter(keep)


def add_class_weights(df, label_col):
    """Poids 'balanced' calcules sur train : w_c = n / (k * n_c)."""
    from pyspark.sql import functions as F
    cnt = {r[label_col]: r["count"] for r in
           df.filter(F.col("split") == "train").groupBy(label_col).count().collect()}
    n, k = sum(cnt.values()), len(cnt)
    w = F.create_map(*[x for c, nc in cnt.items() for x in (F.lit(c), F.lit(n / (k * nc)))])
    return df.withColumn("w", w[F.col(label_col)])


# ---------------------------------------------------------------- modeles
def parse_params(text):
    """'numTrees=100,maxDepth=10' -> {'numTrees': 100, 'maxDepth': 10}."""
    out = {}
    for kv in filter(None, (text or "").split(",")):
        k, v = kv.split("=")
        k = k.strip()
        out[k] = int(v) if k in INT_PARAMS else float(v)
    return out


def parse_grid(text):
    """'numTrees=50,100;maxDepth=5,10' -> liste de dicts (produit cartesien)."""
    axes = []
    for part in filter(None, (text or "").split(";")):
        k, vals = part.split("=")
        k = k.strip()
        axes.append([(k, int(v) if k in INT_PARAMS else float(v)) for v in vals.split(",")])
    return [dict(c) for c in itertools.product(*axes)] if axes else [{}]


def params_tag(params):
    return ",".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in sorted(params.items()))


def make_estimator(model, task, seed, weight_col=None, params=None):
    """Estimateur Spark MLlib. Valeurs par defaut raisonnables pour un PC de
    8 a 16 Go ; a regler avec --grid sur val."""
    from pyspark.ml.classification import (GBTClassifier, LogisticRegression,
                                           OneVsRest, RandomForestClassifier)
    p = params or {}
    label = "y_bin" if task == "bin" else "y_fam_id"
    if model == "logreg":
        est = LogisticRegression(
            featuresCol="features", labelCol=label,
            family="binomial" if task == "bin" else "multinomial",
            maxIter=p.get("maxIter", 100), regParam=p.get("regParam", 1e-3),
            elasticNetParam=p.get("elasticNetParam", 0.0), standardization=False)
    elif model == "rf":
        est = RandomForestClassifier(
            featuresCol="features", labelCol=label, seed=seed,
            numTrees=p.get("numTrees", 100), maxDepth=p.get("maxDepth", 10),
            maxBins=p.get("maxBins", 64), minInstancesPerNode=p.get("minInstancesPerNode", 1),
            subsamplingRate=p.get("subsamplingRate", 1.0), featureSubsetStrategy="sqrt")
    elif model in ("gbt", "ovr_gbt"):
        if model == "gbt" and task != "bin":
            raise ValueError("gbt = binaire seulement ; en multi-classes : --model ovr_gbt")
        if model == "ovr_gbt" and task != "fam":
            raise ValueError("ovr_gbt = multi-classes seulement ; en binaire : --model gbt")
        gbt = GBTClassifier(
            featuresCol="features", labelCol=label, seed=seed,
            maxIter=p.get("maxIter", 50), maxDepth=p.get("maxDepth", 5),
            stepSize=p.get("stepSize", 0.1), maxBins=p.get("maxBins", 64),
            subsamplingRate=p.get("subsamplingRate", 1.0))
        if weight_col:
            gbt.setWeightCol(weight_col)
        if model == "gbt":
            return gbt
        est = OneVsRest(classifier=gbt, featuresCol="features", labelCol=label)
        if weight_col:
            est.setWeightCol(weight_col)
        return est
    else:
        raise ValueError(f"modele inconnu : {model} (choix : {MODELS})")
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


def calibrate_threshold(d_val, fpr_target):
    """Seuil = quantile (1 - fpr_target) des scores Benign de VAL. Avec la regle
    score > seuil, le FPR sur val est <= fpr_target (meme point de fonctionnement
    que R3)."""
    benign = d_val["score"][d_val["y_bin"] == 0]
    return float(np.quantile(benign, 1 - fpr_target, method="higher"))


def calibrated_metrics(d, thr):
    """precision / rappel / detection par famille au seuil calibre (suffixe _cal)."""
    y, s = d["y_bin"], d["score"]
    p, r, f1 = M.prf_at_threshold(y, s, thr)
    out = {"threshold_cal": thr, "precision_cal": p, "recall_cal": r, "f1_cal": f1}
    pred = M.predict_at_threshold(s, thr)
    for fam, rate in M.detection_rate_per_family(d["y_fam"], pred, CLASSES).items():
        if not np.isnan(rate):
            out[f"{'fpr' if fam == 'Benign' else 'detect'}_{fam}_cal"] = rate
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
def prepare(args, spark):
    """Lecture, cibles, split, controles, variables (log1p), poids. Mis en cache."""
    df = load(spark, args.input)
    split_feats = None
    if args.features_file:                       # split sur split_hash si present
        import yaml
        with open(args.features_file) as f:
            split_feats = yaml.safe_load(f).get("split_hash")
    df, added = ensure_targets_and_split(df, args.split_seed, split_feats,
                                         args.split_table, args.local_split)
    if added:
        print(f"[E] ajoute par 04_split : {added}")
    warnings, counts = check_schema(df)
    for w in warnings:
        print(f"[E] ATTENTION {w}")

    feats = feature_list(df, args.features_file,
                         [c for c in (args.drop or "").split(",") if c])
    print(f"[E] {len(feats)} variables : {feats}")
    df, feat_cols = add_log_features(df, feats)

    if args.undersample:
        df = undersample_benign(df, args.undersample, args.seed)
        print(f"[E] sous-echantillonnage : {args.undersample:g} du Benign du train garde")

    label = "y_bin" if args.task == "bin" else "y_fam_id"
    weight_col = None
    if args.class_weight:
        df, weight_col = add_class_weights(df, label), "w"
    return df.cache(), feat_cols, weight_col


def fit_and_evaluate(df, feat_cols, weight_col, args, params, eval_splits, name_suffix=""):
    """Entraine sur train, evalue sur eval_splits, ecrit les lignes du CSV."""
    t0 = time.time()
    est = make_estimator(args.model, args.task, args.seed, weight_col, params)
    model = build_pipeline(feat_cols, est).fit(df.filter("split = 'train'"))
    fit_s = time.time() - t0

    base = (args.model + ("_cw" if args.class_weight else "")
            + (f"_us{args.undersample:g}" if args.undersample else ""))
    tag = params_tag(params)
    model_name = f"{base}_{args.task}" + (f"[{tag}]" if tag else "") + name_suffix
    results = {}
    preds = {s: predictions_to_numpy(model.transform(df.filter(f"split = '{s}'")), args.task)
             for s in eval_splits}
    thr_cal = None
    if args.task == "bin" and args.fpr_target and "val" in preds:
        thr_cal = calibrate_threshold(preds["val"], args.fpr_target)   # VAL uniquement
    for s in eval_splits:
        d = preds[s]
        if args.task == "bin":
            mets = binary_metrics(d, args.threshold)
            if thr_cal is not None:
                mets.update(calibrated_metrics(d, thr_cal))
        else:
            mets, cm = multiclass_metrics(d)
            if args.confusion_dir:
                os.makedirs(args.confusion_dir, exist_ok=True)
                safe = (model_name.replace("[", "_").replace("]", "")
                        .replace(",", "_").replace("=", ""))
                np.savetxt(os.path.join(args.confusion_dir,
                           f"cm_{args.experiment}_{safe}_{s}.csv"),
                           cm, fmt="%d", delimiter=",", header=",".join(CLASSES))
        mets["n_rows"] = len(d["y_bin"])
        if s == "train":
            mets["fit_seconds"] = fit_s
        results[s] = mets
        for m, v in mets.items():
            M.save_result(args.results, args.experiment, model_name,
                          args.dataset, s, m, v, args.seed)
        main_m = "pr_auc" if args.task == "bin" else "macro_f1"
        print(f"[E] {model_name:40s} {s:5s} n={mets['n_rows']:>8d}  "
              f"{main_m}={mets.get(main_m, float('nan')):.4f}")
    return results, model


def run(args, spark):
    if args.grid and args.final:
        raise ValueError("--grid et --final sont incompatibles : on regle sur val, "
                         "puis on relance le meilleur reglage avec --params ... --final")
    if args.grid and args.model_out:
        raise ValueError("--model-out avec --grid : relancer le meilleur reglage avec --params")
    df, feat_cols, weight_col = prepare(args, spark)
    main_m = "pr_auc" if args.task == "bin" else "macro_f1"

    if args.grid:
        combos = [{**parse_params(args.params), **g} for g in parse_grid(args.grid)]
        print(f"[E] grille : {len(combos)} reglages, evalues sur val uniquement")
        scores = []
        for params in combos:
            res, _ = fit_and_evaluate(df, feat_cols, weight_col, args, params, ["val"])
            scores.append((res["val"].get(main_m, float("nan")), params))
        best_score, best = max(scores, key=lambda x: x[0])
        print(f'[E] MEILLEUR sur val : {main_m}={best_score:.4f} avec --params "{params_tag(best)}"')
        df.unpersist()
        return {"grid": scores, "best": best}

    eval_splits = ["train", "val"] + (["test"] if args.final else [])
    results, model = fit_and_evaluate(df, feat_cols, weight_col, args,
                                      parse_params(args.params), eval_splits)
    if args.model_out:
        model.write().save(args.model_out)        # echoue si le dossier existe : jamais ecrase
        print(f"[E] modele sauvegarde : {args.model_out}")
    df.unpersist()
    return results


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R2 - modeles supervises")
    p.add_argument("--input", required=True, help="dossier Parquet ou fichier .csv")
    p.add_argument("--dataset", required=True, help="nom de la livraison (ex. gold_sample_v0)")
    p.add_argument("--experiment", default="E1")
    p.add_argument("--model", default="logreg", choices=MODELS)
    p.add_argument("--task", default="bin", choices=["bin", "fam"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-file", help="YAML avec une cle `features:`")
    p.add_argument("--split-table", help="table officielle row_id -> split "
                   "(R2/split_v1/split_labels_v1.parquet), si les donnees n'ont pas de split")
    p.add_argument("--local-split", action="store_true",
                   help="calcule un split local : TESTS / faux jeux uniquement")
    p.add_argument("--drop", help="variables a retirer, separees par des virgules (ablation)")
    p.add_argument("--class-weight", action="store_true", help="poids 'balanced' (phase 4)")
    p.add_argument("--undersample", type=float,
                   help="fraction du Benign du TRAIN gardee, ex. 0.1 (phase 4)")
    p.add_argument("--split-seed", type=int, default=42,
                   help="graine du split local (--local-split) ; independante de --seed")
    p.add_argument("--params", help="hyperparametres fixes, ex. 'numTrees=100,maxDepth=10'")
    p.add_argument("--grid", help="grille sur val, ex. 'numTrees=50,100;maxDepth=8,12'")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--fpr-target", type=float, default=0.01,
                   help="binaire : seuil calibre sur le Benign de val pour ce FPR "
                        "(metriques *_cal, meme point de fonctionnement que R3) ; 0 = desactive")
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
