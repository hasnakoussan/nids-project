import pandas as pd
import numpy as np

FILE = (
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
)

LABELS = ["Label", "Attack"]

print("===== FEATURE QUALITY PROFILE =====")

stats = None

for chunk in pd.read_csv(FILE, chunksize=100_000):
    features = chunk.drop(columns=LABELS, errors="ignore")

    current = pd.DataFrame(index=features.columns)
    current["missing"] = features.isna().sum()
    current["zeros"] = features.eq(0).sum()
    current["unique"] = features.nunique(dropna=True)

    numeric = features.select_dtypes(include="number")
    current["infinite"] = np.isinf(numeric).sum().reindex(
        features.columns, fill_value=0
    )

    if stats is None:
        stats = current
    else:
        stats["missing"] += current["missing"]
        stats["zeros"] += current["zeros"]
        stats["infinite"] += current["infinite"]

        # Cardinality exacte fusionnée des valeurs distinctes
        for col in features.columns:
            stats.loc[col, "unique"] = np.nan

# Recalculer les cardinalités exactes sur le dataset complet,
# une feature à la fois, pour limiter la mémoire.
for col in pd.read_csv(FILE, nrows=0).columns:
    if col in LABELS:
        continue

    values = pd.read_csv(FILE, usecols=[col])[col]
    stats.loc[col, "unique"] = values.nunique(dropna=True)

total_rows = sum(
    len(chunk)
    for chunk in pd.read_csv(FILE, usecols=["Label"], chunksize=100_000)
)

stats["zero_pct"] = (stats["zeros"] / total_rows * 100).round(2)
stats["missing_pct"] = (stats["missing"] / total_rows * 100).round(2)

stats["type"] = [
    "numeric" if pd.api.types.is_numeric_dtype(
        pd.read_csv(FILE, usecols=[col], nrows=10)[col]
    ) else "categorical"
    for col in stats.index
]

stats = stats[
    ["type", "unique", "zeros", "zero_pct",
     "missing", "missing_pct", "infinite"]
].sort_values(["unique", "zero_pct"])

print("Rows:", total_rows)
print("Features:", len(stats))

print("\n===== CONSTANT FEATURES =====")
print(stats[stats["unique"] <= 1].to_string())

print("\n===== FEATURES WITH >= 90% ZEROS =====")
print(stats[stats["zero_pct"] >= 90].to_string())

print("\n===== COMPLETE PROFILE =====")
print(stats.to_string())

output = "R1/reports/feature_quality_profile.csv"
import os
os.makedirs("R1/reports", exist_ok=True)
stats.to_csv(output)

print("\nReport saved:", output)
