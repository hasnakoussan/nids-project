"""leakage.py (R2, phase 5) - tests de fuite, sur VAL uniquement.

Trois tests :
  ablation   : modele de reference (toutes les variables), puis le meme modele
               sans chaque groupe de variables (ports, L7_PROTO, TTL, ...).
               Une forte baisse = le modele depend beaucoup de ce groupe.
  une_var    : un modele par variable SEULE. Une variable qui suffit presque
               a tout predire (PR-AUC >= 0.95 en binaire) est un raccourci suspect.
  doublons   : groupes de flux identiques presents dans plus d'un split, sur
               split_hash et sur toutes les variables du modele (attendu : 0).
Les donnees sont preparees UNE fois ; chaque essai ne refait que l'entrainement.

Exemple :
  python src/models/leakage.py --local --input <rf_train_balanced_v1> \\
      --split-table R2/split_v1/split_labels_v1.parquet \\
      --features-file conf/features.yaml --dataset rf_train_balanced_v1 \\
      --model rf --task bin --params "numTrees=50,maxDepth=10"
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from models import supervised as S  # noqa: E402

DEFAULT_GROUPS = {
    "ports": ["L4_SRC_PORT", "L4_DST_PORT"],
    "l7_proto": ["L7_PROTO"],
    "protocol": ["PROTOCOL"],
    "ttl": ["MIN_TTL", "MAX_TTL"],
    "tcp_win": ["TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT"],
    "tcp_flags": ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"],
    "debits": ["SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT"],
    "dns_ftp": ["DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"],
}
SUSPECT_SINGLE = {"bin": 0.95, "fam": 0.80}      # seuil "une variable suffit"
STRONG_DROP = 0.05                               # baisse "dependance forte"


def parse_groups(text):
    if not text:
        return dict(DEFAULT_GROUPS)
    out = {}
    for part in filter(None, text.split(";")):
        name, cols = part.split("=")
        out[name.strip()] = [c.strip() for c in cols.split(",") if c.strip()]
    return out


def main_metric(task):
    return "pr_auc" if task == "bin" else "macro_f1"


def run_ablation(df, feat_cols, weight_col, args, groups):
    m = main_metric(args.task)
    params = S.parse_params(args.params)
    base, _ = S.fit_and_evaluate(df, feat_cols, weight_col, args, params, ["val"],
                                 name_suffix="{abl:aucune}")
    ref = base["val"].get(m, float("nan"))
    rows = [{"test": "ablation", "retire": "(reference)", "n_vars": len(feat_cols),
             "metric": m, "value": ref, "delta": 0.0, "verdict": ""}]
    for name, cols in groups.items():
        drop = {"f_" + c for c in cols}
        present = drop & set(feat_cols)
        if not present:
            print(f"[L] groupe {name} ignore : aucune variable presente")
            continue
        sub = [c for c in feat_cols if c not in drop]
        res, _ = S.fit_and_evaluate(df, sub, weight_col, args, params, ["val"],
                                    name_suffix="{abl:-" + name + "}")
        v = res["val"].get(m, float("nan"))
        delta = v - ref
        rows.append({"test": "ablation", "retire": name, "n_vars": len(sub), "metric": m,
                     "value": v, "delta": delta,
                     "verdict": "DEPENDANCE FORTE" if delta <= -STRONG_DROP else ""})
    return rows


def run_single(df, feat_cols, weight_col, args, only=None):
    m = main_metric(args.task)
    params = S.parse_params(args.params)
    cols = [c for c in feat_cols if only is None or c[2:] in only]
    rows = []
    for c in cols:
        res, _ = S.fit_and_evaluate(df, [c], weight_col, args, params, ["val"],
                                    name_suffix="{seule:" + c[2:] + "}")
        v = res["val"].get(m, float("nan"))
        rows.append({"test": "une_var", "retire": c[2:], "n_vars": 1, "metric": m,
                     "value": v, "delta": float("nan"),
                     "verdict": "SUSPECT" if v >= SUSPECT_SINGLE[args.task] else ""})
    return sorted(rows, key=lambda r: -r["value"])


def run_duplicates(df, feats, split_hash):
    rows = []
    for name, cols in (("split_hash", split_hash), ("toutes_variables", feats)):
        if not cols:
            continue
        n = S.SP.overlap_count(df, cols)
        rows.append({"test": "doublons", "retire": name, "n_vars": len(cols),
                     "metric": "groupes_dans_plusieurs_splits", "value": n,
                     "delta": float("nan"), "verdict": "OK" if n == 0 else "FUITE"})
    return rows


def run_all(args, spark):
    prep_args = S.parse_args(_supervised_argv(args))
    df, feat_cols, weight_col = S.prepare(prep_args, spark)
    feats = [c[2:] for c in feat_cols]
    split_hash = None
    if args.features_file:
        import yaml
        with open(args.features_file) as f:
            split_hash = yaml.safe_load(f).get("split_hash")
    rows = []
    if "doublons" in args.tests:
        rows += run_duplicates(df, feats, split_hash)
    if "ablation" in args.tests:
        rows += run_ablation(df, feat_cols, weight_col, prep_args, parse_groups(args.groups))
    if "une_var" in args.tests:
        only = set(args.single_features.split(",")) if args.single_features else None
        rows += run_single(df, feat_cols, weight_col, prep_args, only)
    df.unpersist()
    return pd.DataFrame(rows)


def _supervised_argv(args):
    argv = ["--input", args.input, "--dataset", args.dataset, "--experiment", args.experiment,
            "--model", args.model, "--task", args.task, "--seed", str(args.seed),
            "--results", args.results, "--confusion-dir", args.confusion_dir,
            "--fpr-target", "0"]
    for flag, val in (("--features-file", args.features_file),
                      ("--split-table", args.split_table), ("--params", args.params)):
        if val:
            argv += [flag, val]
    if args.local_split:
        argv.append("--local-split")
    if args.class_weight:
        argv.append("--class-weight")
    return argv


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R2 phase 5 - tests de fuite")
    p.add_argument("--input", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--experiment", default="E4")
    p.add_argument("--model", default="rf", choices=S.MODELS)
    p.add_argument("--task", default="bin", choices=["bin", "fam"])
    p.add_argument("--params", default="numTrees=30,maxDepth=8")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tests", default="doublons,ablation,une_var")
    p.add_argument("--groups", help="ex. 'ports=L4_SRC_PORT,L4_DST_PORT;ttl=MIN_TTL,MAX_TTL'")
    p.add_argument("--single-features", help="limiter le test une_var a ces variables")
    p.add_argument("--class-weight", action="store_true")
    p.add_argument("--features-file")
    p.add_argument("--split-table")
    p.add_argument("--local-split", action="store_true", help="TESTS uniquement")
    p.add_argument("--results", default=os.path.join(S.ROOT, "results", "results_r2.csv"))
    p.add_argument("--confusion-dir", default=os.path.join(S.ROOT, "results"))
    p.add_argument("--summary", help="CSV du resume (defaut : results/leakage_<model>_<task>.csv)")
    p.add_argument("--local", action="store_true", help="Spark local (hors cluster)")
    a = p.parse_args(argv)
    a.tests = [t.strip() for t in a.tests.split(",")]
    a.summary = a.summary or os.path.join(S.ROOT, "results", f"leakage_{a.model}_{a.task}.csv")
    return a


def main(argv=None):
    from pyspark.sql import SparkSession
    args = parse_args(argv)
    b = (SparkSession.builder.appName(f"R2-{args.experiment}-leakage")
         .config("spark.sql.shuffle.partitions", "8").config("spark.ui.showConsoleProgress", "false"))
    if args.local:
        b = (b.master("local[*]").config("spark.driver.memory", "8g")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.eventLog.enabled", "false").config("spark.hadoop.fs.defaultFS", "file:///"))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        out = run_all(args, spark)
        os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
        out.to_csv(args.summary, index=False)
        pd.set_option("display.width", 160)
        for t, g in out.groupby("test", sort=False):
            print(f"\n== {t} {'(toutes les donnees)' if t == 'doublons' else '(val)'} ==")
            print(g.drop(columns="test").round(4).to_string(index=False))
        print(f"\n[L] resume -> {args.summary}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
