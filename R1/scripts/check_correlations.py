from contextlib import redirect_stdout
from pathlib import Path
import io


def main():
    import pandas as pd
    import numpy as np

    file = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

    pairs = [
        ("LONGEST_FLOW_PKT", "MAX_IP_PKT_LEN"),
        ("ICMP_TYPE", "ICMP_IPV4_TYPE"),
        ("OUT_BYTES", "RETRANSMITTED_OUT_BYTES"),
        ("MIN_TTL", "MAX_TTL"),
        ("IN_BYTES", "RETRANSMITTED_IN_BYTES"),
        ("TCP_FLAGS", "CLIENT_TCP_FLAGS"),
        ("TCP_FLAGS", "SERVER_TCP_FLAGS"),
        ("OUT_BYTES", "OUT_PKTS"),
    ]

    columns = sorted(set(c for pair in pairs for c in pair))
    df = pd.read_csv(file, usecols=columns)

    print("===== FULL DATASET CORRELATION CHECK =====")
    print("Rows analyzed:", len(df))

    for a, b in pairs:
        x = df[a]
        y = df[b]

        corr = x.corr(y)
        equal = (x == y).mean() * 100

        print(f"\n{a} <-> {b}")
        print(f"Pearson correlation: {corr:.6f}")
        print(f"Exactly equal values: {equal:.2f}%")
        print(f"Different values: {(x != y).sum():,}")


if __name__ == "__main__":
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        main()

    output = buffer.getvalue()
    print(output, end="")

    report = Path("R1/reports/check_correlations.txt")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(output, encoding="utf-8")

    print(f"Report saved: {report}")
