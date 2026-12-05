import pandas as pd

FILE = (
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
)

OUTPUT = "R1/reports/duration_analysis.txt"

columns = [
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    "Label",
    "Attack",
]

df = pd.read_csv(FILE, usecols=columns)

lines = []

def log(message=""):
    print(message)
    lines.append(str(message))

log("===== DURATION FEATURES INVESTIGATION =====")
log(f"Rows analyzed: {len(df):,}")

duration_cols = columns[:3]

log("\n===== ZERO AND NON-ZERO DISTRIBUTION =====")

for col in duration_cols:
    zero_count = (df[col] == 0).sum()
    nonzero_count = (df[col] != 0).sum()

    log(f"\n{col}")
    log(f"Zero: {zero_count:,} ({zero_count / len(df) * 100:.2f}%)")
    log(f"Non-zero: {nonzero_count:,} ({nonzero_count / len(df) * 100:.2f}%)")
    log(f"Minimum: {df[col].min()}")
    log(f"Maximum: {df[col].max()}")
    log(f"Mean: {df[col].mean():.4f}")
    log(f"Median: {df[col].median():.4f}")
    log("Most frequent values:")
    log(df[col].value_counts().head(10).to_string())

log("\n===== DISTRIBUTION BY LABEL =====")

for col in duration_cols:
    log(f"\n{col}")
    result = df.groupby("Label")[col].agg(
        ["count", "mean", "median", "min", "max"]
    )
    log(result.to_string())

log("\n===== ZERO RATE BY LABEL =====")

for col in duration_cols:
    result = df.assign(is_zero=df[col] == 0).groupby("Label")["is_zero"].mean() * 100
    log(f"\n{col}")
    log(result.to_string())

log("\n===== DISTRIBUTION BY ATTACK FAMILY =====")

for col in duration_cols:
    result = df.groupby("Attack")[col].agg(
        ["count", "mean", "median"]
    )
    log(f"\n{col}")
    log(result.to_string())

log("\n===== RELATION BETWEEN DURATION FEATURES =====")
log(df[duration_cols].corr().to_string())

with open(OUTPUT, "w") as f:
    f.write("\n".join(lines))

print(f"\nReport saved: {OUTPUT}")
