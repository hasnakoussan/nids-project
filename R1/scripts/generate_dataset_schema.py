import csv
from pathlib import Path
import pandas as pd

DATA = Path("datasets/NF-UNSW-NB15-v2/raw/extracted/fe6cb615d161452c_MOHANAD_A4706/data/NF-UNSW-NB15-v2.csv")
OUTPUT = Path("R1/schema/dataset_schema.csv")

descriptions = {
    "IPV4_SRC_ADDR": "Adresse IPv4 source du flux.",
    "L4_SRC_PORT": "Port source de la couche transport.",
    "IPV4_DST_ADDR": "Adresse IPv4 destination du flux.",
    "L4_DST_PORT": "Port destination de la couche transport.",
    "PROTOCOL": "Identifiant numérique du protocole IP.",
    "L7_PROTO": "Identifiant du protocole applicatif de couche 7.",
    "IN_BYTES": "Nombre d'octets dans le sens entrant du flux.",
    "IN_PKTS": "Nombre de paquets dans le sens entrant du flux.",
    "OUT_BYTES": "Nombre d'octets dans le sens sortant du flux.",
    "OUT_PKTS": "Nombre de paquets dans le sens sortant du flux.",
    "TCP_FLAGS": "Valeur agrégée des indicateurs TCP observés.",
    "CLIENT_TCP_FLAGS": "Indicateurs TCP associés au côté client.",
    "SERVER_TCP_FLAGS": "Indicateurs TCP associés au côté serveur.",
    "FLOW_DURATION_MILLISECONDS": "Durée totale du flux en millisecondes.",
    "DURATION_IN": "Durée associée au trafic entrant.",
    "DURATION_OUT": "Durée associée au trafic sortant.",
    "MIN_TTL": "Valeur minimale du TTL observée.",
    "MAX_TTL": "Valeur maximale du TTL observée.",
    "LONGEST_FLOW_PKT": "Taille du plus grand paquet du flux.",
    "SHORTEST_FLOW_PKT": "Taille du plus petit paquet du flux.",
    "MIN_IP_PKT_LEN": "Taille minimale de paquet IP observée.",
    "MAX_IP_PKT_LEN": "Taille maximale de paquet IP observée.",
    "SRC_TO_DST_SECOND_BYTES": "Mesure du débit en octets par seconde source vers destination.",
    "DST_TO_SRC_SECOND_BYTES": "Mesure du débit en octets par seconde destination vers source.",
    "RETRANSMITTED_IN_BYTES": "Nombre d'octets retransmis dans le sens entrant.",
    "RETRANSMITTED_IN_PKTS": "Nombre de paquets retransmis dans le sens entrant.",
    "RETRANSMITTED_OUT_BYTES": "Nombre d'octets retransmis dans le sens sortant.",
    "RETRANSMITTED_OUT_PKTS": "Nombre de paquets retransmis dans le sens sortant.",
    "SRC_TO_DST_AVG_THROUGHPUT": "Débit moyen source vers destination, selon l'unité du dataset.",
    "DST_TO_SRC_AVG_THROUGHPUT": "Débit moyen destination vers source, selon l'unité du dataset.",
    "NUM_PKTS_UP_TO_128_BYTES": "Nombre de paquets de taille jusqu'à 128 octets.",
    "NUM_PKTS_128_TO_256_BYTES": "Nombre de paquets de taille comprise entre 128 et 256 octets.",
    "NUM_PKTS_256_TO_512_BYTES": "Nombre de paquets de taille comprise entre 256 et 512 octets.",
    "NUM_PKTS_512_TO_1024_BYTES": "Nombre de paquets de taille comprise entre 512 et 1024 octets.",
    "NUM_PKTS_1024_TO_1514_BYTES": "Nombre de paquets de taille comprise entre 1024 et 1514 octets.",
    "TCP_WIN_MAX_IN": "Valeur maximale de fenêtre TCP dans le sens entrant.",
    "TCP_WIN_MAX_OUT": "Valeur maximale de fenêtre TCP dans le sens sortant.",
    "ICMP_TYPE": "Type de message ICMP observé.",
    "ICMP_IPV4_TYPE": "Type de message ICMP pour IPv4.",
    "DNS_QUERY_ID": "Identifiant de transaction de la requête DNS.",
    "DNS_QUERY_TYPE": "Type de requête DNS.",
    "DNS_TTL_ANSWER": "Valeur TTL de la réponse DNS.",
    "FTP_COMMAND_RET_CODE": "Code de retour associé à une commande FTP.",
    "Label": "Étiquette binaire : 0 pour Benign, 1 pour Attack.",
    "Attack": "Famille d'attaque ou valeur Benign."
}

sample = pd.read_csv(DATA, nrows=10000)
rows = []

for col in sample.columns:
    dtype = str(sample[col].dtype)
    if dtype.startswith("int"):
        semantic_type = "integer"
    elif dtype.startswith("float"):
        semantic_type = "float"
    else:
        semantic_type = "string"

    if col in ("Label", "Attack"):
        role = "target"
    elif col in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR"):
        role = "network_identifier"
    else:
        role = "network_feature"

    rows.append({
        "column": col,
        "pandas_dtype_sample_10000": dtype,
        "semantic_type": semantic_type,
        "role": role,
        "description": descriptions.get(col, "Description à confirmer.")
    })

if len(rows) != 45:
    raise SystemExit(f"Erreur : {len(rows)} colonnes détectées au lieu de 45.")

with OUTPUT.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print(f"Schéma créé : {OUTPUT}")
print(f"Colonnes documentées : {len(rows)}")
print("Types détectés sur les 10 000 premières lignes :")
print(pd.Series([r["semantic_type"] for r in rows]).value_counts().to_string())
