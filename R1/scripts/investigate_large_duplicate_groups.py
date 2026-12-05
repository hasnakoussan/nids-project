from pathlib import Path
import pandas as pd

FILE = Path("datasets/NF-UNSW-NB15-v2/processed/ae_normal_v1_raw.csv")
REPORT = Path("R1/reports/ae_large_duplicate_groups.txt")

df = pd.read_csv(FILE)

sizes = df.groupby(list(df.columns), dropna=False).size()
large = sizes[sizes >= 100].sort_values(ascending=False)

lines = ["===== LARGE DUPLICATE GROUPS ====="]

for rank, (values, count) in enumerate(large.items(), 1):
    if not isinstance(values, tuple):
        values = (values,)

    row = dict(zip(df.columns, values))
    nonzero = sum(
        pd.notna(v) and v != 0 for v in values
    )

    lines += [
        "",
        f"Group {rank}: {count} identical rows",
        f"Non-zero features: {nonzero}/{len(df.columns)}",
        "Values:",
    ]

    for col, value in row.items():
        lines.append(f"  {col}: {value}")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to: {REPORT}")
