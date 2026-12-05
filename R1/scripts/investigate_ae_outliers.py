from pathlib import Path
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUT = Path("R1/reports/ae_outlier_investigation.txt")
OUT.parent.mkdir(parents=True, exist_ok=True)

cols = [
    "Label", "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN", "DURATION_OUT",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "IN_BYTES", "OUT_BYTES"
]

df = pd.read_csv(DATA, usecols=cols)
df = df[df["Label"] == 0].drop(columns="Label")

lines = ["===== AE OUTLIER INVESTIGATION ====="]

duration_cols = [
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT"
]

for col in duration_cols:
    s = df[col]
    lines += [
        f"\n===== {col} =====",
        f"Unique values: {s.nunique()}",
        "Most frequent values:",
        s.value_counts(dropna=False).head(15).to_string(),
        "Non-zero quantiles:",
        s[s > 0].quantile(
            [0, .25, .5, .75, .9, .95, .99, 1]
        ).to_string()
    ]

for col in ["SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES"]:
    s = df[col]
    lines += [
        f"\n===== {col} =====",
        "Top 15 values:",
        s.nlargest(15).to_string(),
        "Quantiles:",
        s.quantile([.5, .9, .95, .99, .999, 1]).to_string()
    ]

lines += [
    "\n===== ROWS WITH EXTREME SECOND_BYTES =====",
    df.nlargest(10, "SRC_TO_DST_SECOND_BYTES").to_string(index=False),
    df.nlargest(10, "DST_TO_SRC_SECOND_BYTES").to_string(index=False)
]

OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\nReport saved to: {OUT}")
