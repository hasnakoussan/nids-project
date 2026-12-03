"""04_split.py (R2) - colonne `split` : train 60 % / val 20 % / test 20 %.

Pas de timestamp dans NF-UNSW-NB15-v2 : le decoupage n'est pas temporel.
Principe : bucket = hash(graine, 43 variables) mod 100.
  - bucket < 60  -> train ; 60..79 -> val ; 80..99 -> test
  - deux flux au vecteur de variables identique ont le meme bucket, donc le
    meme split : aucun doublon ne se retrouve a la fois en train et en test.
  - deterministe : meme donnees + meme graine = meme split.
  - stratification approximative (en esperance) sur chaque classe.

Usage (cluster) :
    import importlib.util
    spec = importlib.util.spec_from_file_location("split04", "src/etl/04_split.py")
    sp = importlib.util.module_from_spec(spec); spec.loader.exec_module(sp)
    df = sp.add_split(df, seed=42)
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

# Colonnes qui ne sont PAS des variables explicatives
NON_FEATURE_COLS = {"Label", "Attack", "label", "attack",
                    "y_bin", "y_fam", "y_fam_id", "split"}
TRAIN_PCT, VAL_PCT = 60, 20  # le reste (20) = test


def feature_columns(df: DataFrame, features=None):
    """Liste des variables : `features` si fourni, sinon toutes sauf les cibles."""
    if features is not None:
        return list(features)
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def add_split(df: DataFrame, seed: int = 42, features=None) -> DataFrame:
    """Ajoute la colonne `split` (train/val/test). Ne retire aucune ligne."""
    cols = feature_columns(df, features)
    if not cols:
        raise ValueError("Aucune colonne de variables trouvee pour le hachage.")
    h = F.xxhash64(F.lit(seed), *[F.col(c) for c in cols])
    bucket = F.pmod(h, F.lit(100))
    return df.withColumn(
        "split",
        F.when(bucket < TRAIN_PCT, "train")
         .when(bucket < TRAIN_PCT + VAL_PCT, "val")
         .otherwise("test"),
    )


def split_report(df: DataFrame, class_col: str = "Attack") -> DataFrame:
    """Effectifs par classe et par split (pour le tableau du rapport)."""
    return df.groupBy(class_col).pivot("split", ["train", "val", "test"]).count().fillna(0)
