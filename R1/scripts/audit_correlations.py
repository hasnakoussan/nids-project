from contextlib import redirect_stdout
from pathlib import Path
import io


def main():
    import pandas as pd

    FILE = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

    samples = []

    for i, chunk in enumerate(pd.read_csv(FILE, chunksize=100_000)):
        samples.append(chunk.sample(
            n=min(5000, len(chunk)),
            random_state=42 + i
        ))

    df = pd.concat(samples, ignore_index=True)

    # Garder uniquement les variables numériques explicatives
    numeric = df.select_dtypes(include="number").drop(columns=["Label"], errors="ignore")

    corr = numeric.corr()

    print("===== SAMPLE =====")
    print("Rows analyzed:", len(df))
    print("Numeric features:", len(numeric.columns))

    print("\n===== HIGH CORRELATIONS (|r| >= 0.90) =====")

    pairs = []

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            value = corr.iloc[i, j]
            if abs(value) >= 0.90:
                pairs.append((
                    corr.columns[i],
                    corr.columns[j],
                    value
                ))

    pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    if pairs:
        for a, b, value in pairs:
            print(f"{a} <-> {b}: {value:.4f}")
    else:
        print("No highly correlated pairs found.")

    print("\n===== TOP 10 CORRELATIONS =====")
    all_pairs = []

    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            all_pairs.append((
                corr.columns[i],
                corr.columns[j],
                corr.iloc[i, j]
            ))

    all_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    for a, b, value in all_pairs[:10]:
        print(f"{a} <-> {b}: {value:.4f}")


if __name__ == "__main__":
    buffer = io.StringIO()

    with redirect_stdout(buffer):
        main()

    output = buffer.getvalue()
    print(output, end="")

    report = Path("R1/reports/audit_correlations.txt")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(output, encoding="utf-8")

    print(f"Report saved: {report}")
