from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
)
CONFIG = Path("conf/features.yaml")
OUT = Path("R1/reports/duplicate_analysis")
TARGET = np.uint64(12560706500872692102)
CHUNK_SIZE = 200_000

sections = {"features": [], "split_hash": []}
current = None

for line in CONFIG.read_text(encoding="utf-8").splitlines():
    stripped = line.strip()
    if stripped in ("features:", "split_hash:"):
        current = stripped[:-1]
    elif current and stripped.startswith("- "):
        sections[current].append(stripped[2:].strip())

keys = sections["split_hash"]
inspect = [
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR",
    "L4_SRC_PORT", "L4_DST_PORT",
    "PROTOCOL", "L7_PROTO",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT",
    "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "Label", "Attack",
]
columns = list(dict.fromkeys(keys + inspect))
parts = []
offset = 0

for number, chunk in enumerate(
    pd.read_csv(DATA, usecols=columns, chunksize=CHUNK_SIZE), 1
):
    fingerprints = pd.util.hash_pandas_object(
        chunk[keys], index=False
    ).to_numpy(dtype=np.uint64)

    mask = fingerprints == TARGET
    if mask.any():
        selected = chunk.loc[mask].copy()
        selected.insert(0, "source_row_id", np.flatnonzero(mask) + offset)
        parts.append(selected)

    offset += len(chunk)
    print(f"Blocs lus : {number} | Lignes : {offset:,}", end="\r")

if not parts:
    raise RuntimeError("Aucune ligne trouvée pour l'empreinte cible.")

result = pd.concat(parts, ignore_index=True)
OUT.mkdir(parents=True, exist_ok=True)

csv_path = OUT / "largest_split_hash_group_1191_rows.csv"
result.to_csv(csv_path, index=False)

# Vérification de l'égalité réelle sur les 32 colonnes.
unique_vectors = result[keys].drop_duplicates().shape[0]

summary = [
    "===== INSPECTION DU GROUPE MIXTE split_hash =====",
    f"Empreinte cible : {int(TARGET)}",
    f"Nombre de lignes extraites : {len(result)}",
    f"Nombre de vecteurs distincts sur les 32 features : {unique_vectors}",
    f"Nombre de vecteurs identiques : {unique_vectors == 1}",
    "",
    "===== REPARTITION LABEL / ATTACK =====",
    result.groupby(["Label", "Attack"], dropna=False).size().to_string(),
]

for col in inspect:
    summary.extend(["", f"===== {col} ====="])
    counts = result[col].value_counts(dropna=False)
    summary.append(f"Valeurs distinctes : {result[col].nunique(dropna=False)}")
    if len(counts) <= 30:
        summary.append(counts.to_string())
    else:
        summary.append(f"Minimum : {result[col].min()}")
        summary.append(f"Maximum : {result[col].max()}")
        summary.append("20 valeurs les plus fréquentes :")
        summary.append(counts.head(20).to_string())

report_path = OUT / "largest_split_hash_group_1191_inspection.txt"
report_path.write_text("\n".join(summary), encoding="utf-8")

print("\n".join(summary))
print(f"\nCSV sauvegardé : {csv_path}")
print(f"Rapport sauvegardé : {report_path}")
