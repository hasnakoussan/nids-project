from contextlib import redirect_stdout
from pathlib import Path
import io


def main():
    import pandas as pd

    file = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

    pairs = [
        "ICMP_TYPE", "ICMP_IPV4_TYPE",
        "OUT_BYTES", "RETRANSMITTED_OUT_BYTES",
        "MIN_TTL", "MAX_TTL"
    ]

    df = pd.read_csv(file, usecols=pairs)

    print("===== ICMP RELATION =====")
    diff = df["ICMP_TYPE"] - df["ICMP_IPV4_TYPE"]
    print("Difference value counts:")
    print(diff.value_counts().head(15))
    print("\nExamples:")
    print(df[["ICMP_TYPE", "ICMP_IPV4_TYPE"]].drop_duplicates().head(15).to_string(index=False))

    print("\n===== OUT_BYTES RELATION =====")
    ratio = df.loc[
        df["OUT_BYTES"] > 0,
        "RETRANSMITTED_OUT_BYTES"
    ] / df.loc[df["OUT_BYTES"] > 0, "OUT_BYTES"]

    print("Retransmitted / total bytes:")
    print(ratio.describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.99]))

    print("\n===== TTL RELATION =====")
    print("MIN_TTL - MAX_TTL:")
    print((df["MIN_TTL"] - df["MAX_TTL"]).describe())
    print("\nMost frequent TTL pairs:")
    print(df.groupby(["MIN_TTL", "MAX_TTL"]).size().sort_values(ascending=False).head(10))


if __name__ == "__main__":
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        main()

    output = buffer.getvalue()
    print(output, end="")

    report = Path("R1/reports/investigate_pairs.txt")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(output, encoding="utf-8")

    print(f"Report saved: {report}")
