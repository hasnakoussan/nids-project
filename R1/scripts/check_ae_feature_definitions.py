from pathlib import Path
import pandas as pd

DOC = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NetFlow_v2_Features.csv"
)

OUT = Path("R1/reports/ae_feature_definitions.txt")

df = pd.read_csv(DOC)
targets = [
    "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN",
    "DURATION_OUT",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "IN_BYTES",
    "OUT_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
]

lines = ["===== OFFICIAL FEATURE DEFINITIONS ====="]

for feature in targets:
    match = df[df.iloc[:, 0].astype(str).str.strip() == feature]
    lines.append(f"\n{feature}")
    if match.empty:
        lines.append("Definition not found")
    else:
        lines.append(match.to_string(index=False))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to: {OUT}")
