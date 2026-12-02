import pandas as pd

source = "datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
output = "datasets/NF-UNSW-NB15-v2/sample_representative.csv"

df = pd.read_csv(source)

# Sélectionner 10 lignes par classe sans supprimer la colonne Attack
sample = (
    df.groupby("Attack")
      .sample(n=10, random_state=42)
      .reset_index(drop=True)
)

sample.to_csv(output, index=False)

print("===== SAMPLE CREATED =====")
print("File:", output)
print("Rows:", len(sample))
print("Columns:", len(sample.columns))
print("\n===== ATTACK DISTRIBUTION =====")
print(sample["Attack"].value_counts())
print("\nAttack column exists:", "Attack" in sample.columns)
