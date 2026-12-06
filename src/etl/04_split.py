"""04_split.py (R2) - labels (y_bin, y_fam, y_fam_id) et colonne `split`.

Pas de timestamp dans NF-UNSW-NB15-v2 : le decoupage n'est pas temporel.
split : train 60 % / val 20 % / test 20 %, valeurs figees "train" "val" "test".

Principe : bucket = hash(graine, variables) mod 100.
  - Deux flux identiques sur les variables donnees ont le MEME bucket, donc le
    meme split, meme si leur label (Attack) est different.
  - Les variables sont normalisees avant hachage (nombre -> double -> texte) :
    7, 7.0 et "7" donnent le meme bucket, quel que soit le schema de chargement.
  - Deterministe : memes donnees + meme graine + memes variables = meme split.
  - Stratification par classe approximative (en esperance), pas exacte.

IMPORTANT : `features` doit etre la liste des variables utilisees par les
modeles (ou la plus petite liste utilisee : si deux flux sont egaux sur la
petite liste ils partagent le split, donc aussi pour toute liste plus grande).

Methode par defaut (--method balanced) : split par groupes STRATIFIE. Les groupes
de flux identiques (sur split_hash) restent entiers, et sont repartis classe par
classe pour viser 60/20/20 (certains groupes geants rendent l'objectif impossible
pour quelques classes, ex. Generic : un groupe = 66 % de la classe).
--method hash : version initiale, chaque groupe tire au hasard (add_split).

Sortie par defaut : dataset complet + colonnes ajoutees (format du gold de R1).
--labels-only : table row_id, y_bin, y_fam, y_fam_id, split (jointure par row_id).

Usage cluster :
  spark-submit src/etl/04_split.py --input data.parquet --output out.parquet \
      --seed 42 [--features-file conf/features.yaml] [--report results/split_report.csv]
Usage en Python :
  import importlib.util
  spec = importlib.util.spec_from_file_location("split04", "src/etl/04_split.py")
  sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
  df = sp.add_split(sp.add_targets(df), seed=42, features=[...])
"""
import argparse

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Ordre FIGE = conf/mapping_familles.yaml (un test verifie la coherence)
CLASSES = ["Benign", "Exploits", "Fuzzers", "Generic", "Reconnaissance",
           "DoS", "Analysis", "Backdoor", "Shellcode", "Worms"]

# Colonnes qui ne sont PAS des variables explicatives
NON_FEATURE_COLS = {"Label", "Attack", "label", "attack", "row_id", "src_row_id",
                    "y_bin", "y_fam", "y_fam_id", "split"}
STRING_COLS = {"IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"}
LONG_COLS = {"row_id", "src_row_id"}          # identifiants : entiers (jointures R1)
LABEL_TABLE_COLS = ["row_id", "y_bin", "y_fam", "y_fam_id", "split"]
TRAIN_PCT, VAL_PCT = 60, 20  # le reste (20) = test


def feature_columns(df: DataFrame, features=None):
    """`features` si fourni (verifie), sinon toutes les colonnes sauf les cibles."""
    if features is not None:
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Variables absentes du DataFrame : {missing}")
        return list(features)
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def add_targets(df: DataFrame, label_col="Label", attack_col="Attack") -> DataFrame:
    """Ajoute y_bin (0/1), y_fam (texte) et y_fam_id (0..9, ordre de CLASSES).
    Une classe inconnue donne y_fam_id NULL : a verifier avec check_targets."""
    mapping = F.create_map(*[x for i, c in enumerate(CLASSES)
                             for x in (F.lit(c), F.lit(i))])
    return (df.withColumn("y_bin", F.col(label_col).cast("int"))
              .withColumn("y_fam", F.trim(F.col(attack_col).cast("string")))
              .withColumn("y_fam_id", mapping[F.col("y_fam")]))


def check_targets(df: DataFrame):
    """Leve une erreur si une classe est inconnue ou si y_bin contredit y_fam."""
    bad = df.filter(F.col("y_fam_id").isNull() | F.col("y_bin").isNull()).count()
    if bad:
        raise ValueError(f"{bad} lignes avec classe ou Label inconnu")
    incoh = df.filter((F.col("y_bin") == 1) == (F.col("y_fam") == "Benign")).count()
    if incoh:
        raise ValueError(f"{incoh} lignes ou y_bin contredit y_fam")


def _normalized(cols):
    """Colonnes normalisees pour le hachage : nombre -> double -> texte."""
    return [F.coalesce(F.col(c).cast("double").cast("string"),
                       F.col(c).cast("string")) for c in cols]


def group_report(df: DataFrame, features=None, class_col: str = "y_fam") -> DataFrame:
    """Par classe : nombre de lignes et de vecteurs distincts (groupes de hachage).
    Une classe avec tres peu de groupes se repartit mal entre train/val/test,
    car tous ses doublons vont dans le meme split."""
    cols = feature_columns(df, features)
    g = df.withColumn("_grp", F.xxhash64(*_normalized(cols)))
    return g.groupBy(class_col).agg(F.count(F.lit(1)).alias("rows"),
                                    F.countDistinct("_grp").alias("groups"))


def add_split(df: DataFrame, seed: int = 42, features=None) -> DataFrame:
    """Ajoute la colonne `split` (train/val/test). Ne retire aucune ligne."""
    cols = feature_columns(df, features)
    if not cols:
        raise ValueError("Aucune colonne de variables trouvee pour le hachage.")
    bucket = F.pmod(F.xxhash64(F.lit(seed), *_normalized(cols)), F.lit(100))
    return df.withColumn(
        "split",
        F.when(bucket < TRAIN_PCT, "train")
         .when(bucket < TRAIN_PCT + VAL_PCT, "val")
         .otherwise("test"))


SPLIT_ORDER = ("train", "val", "test")


def _tie_key(grp, seed):
    """Cle de departage deterministe (pseudo-aleatoire) entre groupes de meme taille."""
    import numpy as np
    x = (np.asarray(grp, dtype=np.int64).view(np.uint64) ^ np.uint64(seed)) \
        * np.uint64(0x9E3779B97F4A7C15)
    return x >> np.uint64(11)


def assign_groups_balanced(stats, seed=42, fractions=(0.6, 0.2, 0.2)):
    """Repartit des groupes entiers entre train/val/test, classe par classe.

    stats : DataFrame pandas (grp, classe, n) = nombre de lignes de chaque classe
            dans chaque groupe. Un groupe est rattache a sa classe majoritaire.
    Algorithme glouton : dans chaque classe, groupes du plus gros au plus petit
    (egalites departagees par une cle pseudo-aleatoire derivee de la graine) ;
    chaque groupe va dans le split le plus en retard sur son objectif (retard
    relatif). Un groupe n'est jamais coupe : aucune fuite possible.
    Renvoie un DataFrame pandas (grp, split).
    """
    import numpy as np
    import pandas as pd
    g = (stats.sort_values(["grp", "n", "classe"], ascending=[True, False, True])
              .groupby("grp", sort=False)
              .agg(classe=("classe", "first"), n=("n", "sum"))   # classe majoritaire
              .reset_index())
    g["tie"] = _tie_key(g["grp"].to_numpy(), seed)
    g = g.sort_values(["classe", "n", "tie"], ascending=[True, False, True],
                      kind="mergesort").reset_index(drop=True)
    frac = np.asarray(fractions, dtype=float)
    out = np.empty(len(g), dtype=object)
    for _, idx in g.groupby("classe", sort=True).indices.items():
        sizes = g["n"].to_numpy()[idx]
        target = frac * sizes.sum()
        cur = np.zeros(3)
        for k, size in zip(idx, sizes):
            deficit = (target - cur) / np.maximum(target, 1e-9)
            j = int(np.argmax(deficit))              # egalite -> train, puis val, puis test
            cur[j] += size
            out[k] = SPLIT_ORDER[j]
    return pd.DataFrame({"grp": g["grp"].to_numpy(), "split": out})


def add_split_balanced(df: DataFrame, seed: int = 42, features=None,
                       class_col: str = "y_fam", fractions=(0.6, 0.2, 0.2)) -> DataFrame:
    """Comme add_split (groupes de flux identiques jamais coupes), mais les groupes
    sont repartis pour viser 60/20/20 DANS CHAQUE CLASSE (split par groupes stratifie).
    Necessite la colonne de classe (add_targets avant). Ne retire aucune ligne.
    Les statistiques par groupe (~1e5 lignes) sont calculees sur le driver."""
    cols = feature_columns(df, features)
    if not cols:
        raise ValueError("Aucune colonne de variables trouvee pour le hachage.")
    if class_col not in df.columns:
        raise ValueError(f"Colonne {class_col} absente : appeler add_targets avant.")
    spark = df.sparkSession
    g = df.withColumn("_grp", F.xxhash64(*_normalized(cols)))
    stats = (g.groupBy("_grp", class_col).count()
              .withColumnRenamed("_grp", "grp").withColumnRenamed(class_col, "classe")
              .withColumnRenamed("count", "n").toPandas())
    mapping = spark.createDataFrame(assign_groups_balanced(stats, seed, fractions)) \
        .withColumnRenamed("grp", "_grp")
    return g.join(F.broadcast(mapping), "_grp", "left").drop("_grp")


def overlap_count(df: DataFrame, features=None) -> int:
    """Nombre de groupes (vecteurs identiques) presents dans plus d'un split.
    Doit valoir 0 : c'est la preuve d'absence de fuite par doublons."""
    cols = feature_columns(df, features)
    return (df.withColumn("_grp", F.xxhash64(*_normalized(cols)))
              .groupBy("_grp").agg(F.countDistinct("split").alias("k"))
              .filter("k > 1").count())


def split_report(df: DataFrame, class_col: str = "y_fam") -> DataFrame:
    """Effectifs par classe et par split (tableau du rapport, pour R3)."""
    return (df.groupBy(class_col).pivot("split", ["train", "val", "test"])
              .count().fillna(0))


def read_csv(spark, path: str) -> DataFrame:
    """Lecture CSV a schema explicite (pas d'inferSchema) : tout en double,
    sauf IP et Attack en texte, Label en entier et row_id / src_row_id en long."""
    from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType,
                                   StructField, StructType)
    header = spark.read.csv(path, header=True).columns
    def ftype(c):
        return (StringType() if c in STRING_COLS else
                IntegerType() if c == "Label" else
                LongType() if c in LONG_COLS else DoubleType())
    return spark.read.csv(path, header=True,
                          schema=StructType([StructField(c, ftype(c)) for c in header]))


def _load_features_file(path):
    """(cle, liste) a hacher : cle `split_hash` si presente, sinon `features`."""
    import yaml
    with open(path) as f:
        conf = yaml.safe_load(f)
    key = "split_hash" if "split_hash" in conf else "features"
    return key, list(conf[key])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="dossier Parquet ou fichier .csv")
    p.add_argument("--output", required=True, help="dossier Parquet de sortie (jamais ecrase)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--features-file", help="YAML avec une cle `features:` (liste)")
    p.add_argument("--report", help="CSV du tableau classe x split")
    p.add_argument("--method", choices=["balanced", "hash"], default="balanced",
                   help="balanced (defaut) : groupes repartis 60/20/20 par classe ; "
                        "hash : groupe tire au hasard (version initiale)")
    p.add_argument("--labels-only", action="store_true",
                   help="n'ecrit que row_id, y_bin, y_fam, y_fam_id, split (table de jointure)")
    a = p.parse_args()

    from pyspark.sql import SparkSession
    spark = SparkSession.builder.appName("R2-04_split").getOrCreate()
    df = read_csv(spark, a.input) if a.input.endswith(".csv") else spark.read.parquet(a.input)
    key, feats = _load_features_file(a.features_file) if a.features_file else ("toutes", None)
    cols = feature_columns(df, feats)
    print(f"[04_split] cle '{key}' : {len(cols)} variables hachees : {cols}")
    print(f"[04_split] methode : {a.method}, graine : {a.seed}")
    if a.method == "balanced":
        out = add_split_balanced(add_targets(df), seed=a.seed, features=cols)
    else:
        out = add_split(add_targets(df), seed=a.seed, features=cols)
    check_targets(out)
    if a.labels_only:
        if "row_id" not in out.columns:
            raise ValueError("--labels-only demande une colonne row_id dans l'entree")
        out = out.select(*LABEL_TABLE_COLS)
    out.write.mode("errorifexists").parquet(a.output)   # regle : on n'ecrase jamais
    written = spark.read.parquet(a.output)
    rep = split_report(written)
    rep.orderBy("y_fam").show(truncate=False)
    pdf = rep.orderBy("y_fam").toPandas().set_index("y_fam")
    print("[04_split] pourcentages par classe (train / val / test) :")
    print((100 * pdf.div(pdf.sum(axis=1), axis=0)).round(1).to_string())
    if not a.labels_only:
        print(f"[04_split] groupes presents dans plus d'un split (attendu 0) : "
              f"{overlap_count(written, cols)}")
    if not a.labels_only:
        group_report(spark.read.parquet(a.output), cols).orderBy("y_fam").show(truncate=False)
    if a.report:
        rep.orderBy("y_fam").toPandas().to_csv(a.report, index=False)
    spark.stop()


if __name__ == "__main__":
    main()
