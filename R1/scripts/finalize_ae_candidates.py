from pathlib import Path
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUT = Path("R1/reports/ae_candidate_selection.csv")

df = pd.read_csv(DATA)
df = df[df["Label"] == 0]

excluded = {
    "Label", "Attack",
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
    "DNS_QUERY_ID", "MAX_IP_PKT_LEN",
    "FLOW_DURATION_MILLISECONDS",
    "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_SECOND_BYTES",
    "ICMP_TYPE",
}

candidate_cols = [c for c in df.columns if c not in excluded]

rows = []
for col in candidate_cols:
    s = df[col]
    rows.append({
        "feature": col,
        "dtype": str(s.dtype),
        "unique": s.nunique(),
        "zero_pct": round(s.eq(0).mean() * 100, 3),
        "missing": int(s.isna().sum()),
        "decision": "candidate_for_v1"
    })

result = pd.DataFrame(rows).sort_values("feature")
result.to_csv(OUT, index=False)

print(f"Benign rows: {len(df)}")
print(f"Candidate features: {len(result)}")
print(result.to_string(index=False))
print(f"\nReport saved to: {OUT}")
