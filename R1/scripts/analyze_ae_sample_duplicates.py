from pathlib import Path
import pandas as pd

FILE = Path("datasets/NF-UNSW-NB15-v2/processed/ae_normal_v1_raw.csv")
REPORT = Path("R1/reports/ae_sample_duplicates.txt")

df = pd.read_csv(FILE)

sizes = df.groupby(list(df.columns), dropna=False).size()
repeated = sizes[sizes > 1]
distribution = repeated.value_counts().sort_index()

lines = [
    "===== AE SAMPLE DUPLICATE ANALYSIS =====",
    f"Total rows: {len(df)}",
    f"Unique feature vectors: {len(sizes)}",
    f"Rows belonging to repeated groups: {int(repeated.sum())}",
    f"Repeated groups: {len(repeated)}",
    f"Extra repeated rows: {int((repeated - 1).sum())}",
    f"Largest group size: {int(repeated.max()) if len(repeated) else 1}",
    "",
    "===== GROUP SIZE DISTRIBUTION =====",
]

for group_size, group_count in distribution.items():
    lines.append(f"Groups of {group_size}: {group_count}")

REPORT.parent.mkdir(parents=True, exist_ok=True)
REPORT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nReport saved to: {REPORT}")
