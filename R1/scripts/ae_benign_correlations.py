from pathlib import Path
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUT = Path("R1/reports/ae_benign_correlations.txt")

df = pd.read_csv(DATA)
df = df[df["Label"] == 0]

excluded = {
    "Label", "Attack",
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "DNS_QUERY_ID"
}
numeric = df.select_dtypes(include="number").drop(
    columns=list(excluded.intersection(df.columns)),
    errors="ignore"
)

corr = numeric.corr(method="spearman")

lines = [
    "===== BENIGN FEATURE CORRELATIONS =====",
    f"Benign rows: {len(df)}",
    "",
    "===== ABSOLUTE SPEARMAN CORRELATIONS >= 0.95 ====="
]

pairs = []
for i, col1 in enumerate(corr.columns):
    for col2 in corr.columns[i + 1:]:
        value = corr.loc[col1, col2]
        if pd.notna(value) and abs(value) >= 0.95:
            pairs.append((col1, col2, value))

for a, b, value in sorted(pairs, key=lambda x: -abs(x[2])):
    lines.append(f"{a} | {b} | {value:.6f}")

if not pairs:
    lines.append("No pairs found.")

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to: {OUT}")
