from contextlib import redirect_stdout
from pathlib import Path
import io


def main():
    import pandas as pd

    file = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

    cols = ["TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS"]
    df = pd.read_csv(file, usecols=cols)

    print("===== UNIQUE VALUES =====")
    for col in cols:
        print(f"\n{col}: {df[col].nunique()} unique values")
        print(df[col].value_counts().head(10))

    print("\n===== DIFFERENCES BETWEEN FLAGS =====")
    for a, b in [
        ("TCP_FLAGS", "CLIENT_TCP_FLAGS"),
        ("TCP_FLAGS", "SERVER_TCP_FLAGS"),
        ("CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS")
    ]:
        print(f"\n{a} vs {b}")
        print("Identical:", (df[a] == df[b]).mean() * 100, "%")
        print("Different:", (df[a] != df[b]).sum())

    print("\n===== MOST FREQUENT COMBINATIONS =====")
    print(
        df.groupby(cols).size()
          .sort_values(ascending=False)
          .head(15)
    )


if __name__ == "__main__":
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        main()

    output = buffer.getvalue()
    print(output, end="")

    report = Path("R1/reports/investigate_flags.txt")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(output, encoding="utf-8")

    print(f"Report saved: {report}")
