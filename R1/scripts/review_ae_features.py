from pathlib import Path
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUT = Path("R1/reports/ae_feature_review.txt")
OUT.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA)

benign = df[df["Label"] == 0].copy()

excluded = {
    "Label", "Attack",
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
    "DNS_QUERY_ID", "MAX_IP_PKT_LEN"
}

features = [c for c in benign.columns if c not in excluded]

lines = [
    "===== AE FEATURE REVIEW =====",
    f"Total dataset rows: {len(df)}",
    f"Benign rows: {len(benign)}",
    f"Candidate features: {len(features)}",
    "",
    "===== CANDIDATE FEATURE STATISTICS =====",
]

for col in features:
    s = benign[col]
    lines.append(
        f"{col} | dtype={s.dtype} | "
        f"unique={s.nunique()} | "
        f"zero_pct={(s.eq(0).mean() * 100):.2f}% | "
        f"missing={s.isna().sum()} | "
        f"min={s.min()} | max={s.max()}"
    )

lines += [
    "",
    "Excluded provisionally:",
    *sorted(excluded),
    "",
    "NOTE: This is a preliminary review, not the final model feature list."
]

OUT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nReport saved to: {OUT}")
