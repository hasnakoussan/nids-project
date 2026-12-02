import pandas as pd

path = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"

chunks = pd.read_csv(
    path,
    usecols=["L7_PROTO", "Label"],
    chunksize=100000
)

offset = 0

print("===== DECIMAL DISTRIBUTION BY FILE POSITION =====")

for chunk in chunks:
    decimal = chunk["L7_PROTO"] % 1 != 0

    if decimal.any():
        print(
            f"Rows {offset} - {offset + len(chunk) - 1}: "
            f"{decimal.sum()} decimal rows, "
            f"{(chunk.loc[decimal, 'Label'] == 1).sum()} attacks"
        )

    offset += len(chunk)
