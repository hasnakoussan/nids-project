from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(
    "datasets/NF-UNSW-NB15-v2/raw/extracted/"
    "fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv"
)
CONFIG = Path("conf/features.yaml")
REPORT_DIR = Path("R1/reports/duplicate_analysis")
CHUNK_SIZE = 200_000


def read_feature_lists(path):
    sections = {"features": [], "split_hash": []}
    current = None

    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()

        if stripped in ("features:", "split_hash:"):
            current = stripped[:-1]
        elif current and stripped.startswith("- "):
            sections[current].append(stripped[2:].strip())

    return sections


def analyze_scope(name, columns):
    print(f"\n===== Analyse : {name} ({len(columns)} colonnes) =====")

    required = columns + ["Label", "Attack"]
    hashes_parts = []
    labels_parts = []
    attacks_parts = []
    total_rows = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(DATA, usecols=required, chunksize=CHUNK_SIZE),
        start=1,
    ):
        fingerprints = pd.util.hash_pandas_object(
            chunk[columns], index=False
        ).to_numpy(dtype=np.uint64)

        hashes_parts.append(fingerprints)
        labels_parts.append(chunk["Label"].to_numpy())
        attacks_parts.append(chunk["Attack"].astype(str).to_numpy())

        total_rows += len(chunk)
        print(
            f"  Blocs lus : {chunk_number} | "
            f"Lignes traitées : {total_rows:,}",
            end="\r",
        )

    hashes = np.concatenate(hashes_parts)
    labels = np.concatenate(labels_parts)
    attacks = np.concatenate(attacks_parts)

    grouped = pd.DataFrame({
        "fingerprint": hashes,
        "Label": labels,
        "Attack": attacks,
    })

    stats = grouped.groupby("fingerprint", sort=False).agg(
        rows=("Label", "size"),
        label_count=("Label", "nunique"),
    )

    repeated = stats[stats["rows"] > 1]
    mixed_hashes = stats.index[stats["label_count"] > 1]
    mixed = grouped[grouped["fingerprint"].isin(mixed_hashes)]

    mixed_details = (
        mixed.groupby("fingerprint", sort=False)
        .agg(
            rows=("Label", "size"),
            labels=("Label", lambda s: "|".join(
                sorted(map(str, pd.unique(s)))
            )),
            attack_families=("Attack", lambda s: "|".join(
                sorted(pd.unique(s))
            )),
        )
        .sort_values("rows", ascending=False)
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report = [
        f"===== DUPLICATE ANALYSIS: {name} =====",
        f"Feature count: {len(columns)}",
        f"Rows analyzed: {total_rows:,}",
        f"Unique fingerprints: {len(stats):,}",
        f"Repeated groups (2+ rows): {len(repeated):,}",
        f"Rows in repeated groups: {int(repeated['rows'].sum()):,}",
        f"Extra duplicate rows: {int((repeated['rows'] - 1).sum()):,}",
        f"Groups mixing Label values: {len(mixed_details):,}",
        (
            "Rows in groups mixing Label values: "
            f"{int(mixed_details['rows'].sum()):,}"
        ),
        "",
        "Top mixed groups:",
    ]

    if mixed_details.empty:
        report.append("No mixed-label groups found.")
    else:
        for fingerprint, row in mixed_details.head(30).iterrows():
            report.extend([
                "",
                f"Fingerprint: {fingerprint}",
                f"Rows: {row['rows']}",
                f"Labels: {row['labels']}",
                f"Attack families: {row['attack_families']}",
            ])

    report.extend([
        "",
        "Method: 64-bit pandas row fingerprints over the listed features.",
        "Label and Attack were not used to build the fingerprints.",
        (
            "Note: fingerprint collisions are theoretically possible; "
            "the 64-bit hash makes this risk negligible, but this is "
            "not a formal collision-free equality proof."
        ),
    ])

    report_path = REPORT_DIR / f"{name}.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")

    if not mixed_details.empty:
        mixed_path = REPORT_DIR / f"{name}_mixed_groups.csv"
        mixed_details.to_csv(mixed_path, index_label="fingerprint")

    print("\n".join(report))
    print(f"\nRapport enregistré : {report_path}")


if __name__ == "__main__":
    if not DATA.is_file():
        raise FileNotFoundError(DATA)

    feature_lists = read_feature_lists(CONFIG)

    for scope, columns in feature_lists.items():
        if not columns:
            raise ValueError(f"Aucune colonne trouvée pour {scope}")

        analyze_scope(scope, columns)
