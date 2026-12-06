"""imbalance.py (R2, phase 4) - strategies de desequilibre x graines.

Pour un modele et une tache donnes, lance sur VAL uniquement :
  aucune      : donnees telles quelles
  poids       : --class-weight (poids 'balanced' calcules sur train)
  sous_ech    : --undersample <frac> (Benign du train seulement)
avec plusieurs graines (graine du modele et du tirage ; le split ne change pas).
Chaque lancement ecrit ses lignes dans le CSV de resultats (via supervised.py),
puis un resume moyenne / ecart-type par strategie est ecrit.

Exemple :
  python src/models/imbalance.py --local --input <donnees> \\
      --split-table R2/split_v1/split_labels_v1.parquet \\
      --features-file conf/features.yaml --dataset rf_train_balanced_v1 \\
      --model rf --task fam --params "numTrees=100,maxDepth=12" \\
      --seeds 42,43,44 --undersample 0.1
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, ".."))
from models import supervised as S  # noqa: E402

STRATEGIES = {"aucune": [], "poids": ["--class-weight"], "sous_ech": None}
RARE = ["Worms", "Shellcode", "Backdoor", "Analysis"]


def key_metrics(task):
    if task == "bin":
        return (["pr_auc", "tpr_at_fpr_0.001", "tpr_at_fpr_0.01", "fpr_Benign"]
                + [f"detect_{c}" for c in RARE])
    return ["macro_f1", "accuracy"] + [f"recall_{c}" for c in RARE]


def run_all(args, spark):
    """Lance strategies x graines ; renvoie (lignes brutes, resume)."""
    rows = []
    for strat, extra in STRATEGIES.items():
        if extra is None:
            extra = ["--undersample", str(args.undersample)]
        for seed in args.seeds:
            argv = ["--input", args.input, "--dataset", args.dataset,
                    "--experiment", args.experiment, "--model", args.model,
                    "--task", args.task, "--seed", str(seed),
                    "--results", args.results, "--confusion-dir", args.confusion_dir]
            for flag, val in (("--features-file", args.features_file),
                              ("--split-table", args.split_table),
                              ("--params", args.params), ("--drop", args.drop)):
                if val:
                    argv += [flag, val]
            if args.local_split:
                argv.append("--local-split")
            res = S.run(S.parse_args(argv + extra), spark)
            print(f"[I] {strat:9s} graine={seed} termine")
            for m, v in res["val"].items():
                rows.append({"strategie": strat, "graine": seed, "metric": m, "value": v})
    raw = pd.DataFrame(rows)
    keep = raw[raw["metric"].isin(key_metrics(args.task))]
    summary = (keep.groupby(["strategie", "metric"])["value"]
                   .agg(mean="mean", std="std", n="count").reset_index())
    summary["std"] = summary["std"].fillna(0.0)
    return raw, summary


def format_table(summary, task):
    """Tableau lisible : une ligne par strategie, 'moyenne ± ecart-type'."""
    t = summary.assign(cell=summary.apply(
        lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1))
    t = t.pivot(index="strategie", columns="metric", values="cell")
    cols = [c for c in key_metrics(task) if c in t.columns]
    return t.reindex(index=[s for s in STRATEGIES if s in t.index], columns=cols)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="R2 phase 4 - desequilibre des classes")
    p.add_argument("--input", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--experiment", default="E3")
    p.add_argument("--model", default="rf", choices=S.MODELS)
    p.add_argument("--task", default="fam", choices=["bin", "fam"])
    p.add_argument("--params")
    p.add_argument("--seeds", default="42,43,44")
    p.add_argument("--undersample", type=float, default=0.1)
    p.add_argument("--features-file")
    p.add_argument("--split-table")
    p.add_argument("--local-split", action="store_true", help="TESTS uniquement")
    p.add_argument("--drop")
    p.add_argument("--results", default=os.path.join(S.ROOT, "results", "results_r2.csv"))
    p.add_argument("--confusion-dir", default=os.path.join(S.ROOT, "results"))
    p.add_argument("--summary", help="CSV du resume (defaut : results/imbalance_<model>_<task>.csv)")
    p.add_argument("--local", action="store_true", help="Spark local (hors cluster)")
    a = p.parse_args(argv)
    a.seeds = [int(x) for x in a.seeds.split(",")]
    a.summary = a.summary or os.path.join(S.ROOT, "results",
                                          f"imbalance_{a.model}_{a.task}.csv")
    return a


def main(argv=None):
    from pyspark.sql import SparkSession
    args = parse_args(argv)
    b = SparkSession.builder.appName(f"R2-{args.experiment}-imbalance")
    b = b.config("spark.sql.shuffle.partitions", "8").config("spark.ui.showConsoleProgress", "false")
    if args.local:
        b = (b.master("local[*]").config("spark.driver.memory", "8g")
             .config("spark.driver.host", "127.0.0.1").config("spark.driver.bindAddress", "127.0.0.1")
             .config("spark.eventLog.enabled", "false").config("spark.hadoop.fs.defaultFS", "file:///"))
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try:
        _, summary = run_all(args, spark)
        os.makedirs(os.path.dirname(args.summary) or ".", exist_ok=True)
        summary.to_csv(args.summary, index=False)
        print(f"\n[I] resume (val, {len(args.seeds)} graines) -> {args.summary}")
        print(format_table(summary, args.task).to_string())
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
