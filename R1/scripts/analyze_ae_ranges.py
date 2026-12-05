from pathlib import Path
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUT = Path("R1/reports/ae_numeric_ranges.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

cols = [
    "Label",
    "L4_SRC_PORT", "L4_DST_PORT", "PROTOCOL", "L7_PROTO",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "IN_BYTES", "OUT_BYTES",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "DNS_TTL_ANSWER", "ICMP_TYPE", "DNS_QUERY_TYPE",
    "FTP_COMMAND_RET_CODE"
]

df = pd.read_csv(DATA, usecols=cols)
df = df[df["Label"] == 0].drop(columns="Label")

rows = []
for col in df.columns:
    s = df[col]
    q = s.quantile([0, .25, .50, .75, .90, .95, .99, .999, 1])

    rows.append({
        "feature": col,
        "unique": s.nunique(),
        "zero_pct": round(s.eq(0).mean() * 100, 3),
        "min": q.loc[0],
        "p25": q.loc[.25],
        "median": q.loc[.50],
        "p75": q.loc[.75],
        "p90": q.loc[.90],
        "p95": q.loc[.95],
        "p99": q.loc[.99],
        "p999": q.loc[.999],
        "max": q.loc[1],
    })

result = pd.DataFrame(rows)
result.to_csv(OUT, index=False)

print(result.to_string(index=False))
print(f"\nReport saved to: {OUT}")
