from pathlib import Path
import pandas as pd
import hashlib

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/"
    "data/NF-UNSW-NB15-v2.csv"
)

OUTPUT = Path(
    "datasets/NF-UNSW-NB15-v2/processed/ae_normal_v1_raw.csv"
)

REPORT = Path("R1/reports/ae_normal_v1_raw_validation.txt")

N = 500_000
SEED = 42

excluded = {
    "Label", "Attack",
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
    "DNS_QUERY_ID", "MAX_IP_PKT_LEN",
    "FLOW_DURATION_MILLISECONDS",
    "DST_TO_SRC_SECOND_BYTES",
    "SRC_TO_DST_SECOND_BYTES",
    "ICMP_TYPE",
}

print("Loading dataset...")
df = pd.read_csv(DATA)

benign = df[df["Label"] == 0]
features = [c for c in df.columns if c not in excluded]

if len(benign) < N:
    raise ValueError("Not enough Benign rows.")

sample = benign[features].sample(
    n=N,
    random_state=SEED
).reset_index(drop=True)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

print("Saving sample...")
sample.to_csv(OUTPUT, index=False)

# Validate saved file
check = pd.read_csv(OUTPUT)

sha256 = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()

lines = [
    "===== AE_NORMAL_V1 RAW VALIDATION =====",
    f"Source rows: {len(df)}",
    f"Available Benign rows: {len(benign)}",
    f"Exported rows: {len(check)}",
    f"Features: {len(check.columns)}",
    f"Random seed: {SEED}",
    f"Missing values: {int(check.isna().sum().sum())}",
    f"Infinite values: {int(check.select_dtypes('number').isin([float('inf'), float('-inf')]).sum().sum())}",
    f"Duplicate rows: {int(check.duplicated().sum())}",
    f"File size (MB): {OUTPUT.stat().st_size / (1024**2):.2f}",
    f"SHA256: {sha256}",
    "",
    "===== FEATURE LIST =====",
    *check.columns.tolist(),
    "",
    "NOTE: Raw preliminary Benign-only sample.",
    "No normalization, encoding, or train/validation/test split applied.",
    "Feature selection and preprocessing require R3 validation."
]

REPORT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nDataset: {OUTPUT}")
print(f"Report: {REPORT}")
