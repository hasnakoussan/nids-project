"""Faux gold_sample_v0 au schema NF-UNSW-NB15-v2 (45 colonnes : 43 variables,
Label, Attack). Sert a tester la chaine R2 avant la livraison de R1.
Les valeurs sont synthetiques : AUCUNE conclusion de performance a en tirer.

  python tests/make_fake_gold.py --rows 20000 --output /tmp/fake_gold.csv
"""
import argparse

import numpy as np
import pandas as pd

FEATURES = [
    "IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR", "L4_DST_PORT", "PROTOCOL",
    "L7_PROTO", "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS", "TCP_FLAGS",
    "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS", "FLOW_DURATION_MILLISECONDS",
    "DURATION_IN", "DURATION_OUT", "MIN_TTL", "MAX_TTL", "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS", "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS", "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT", "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES", "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES", "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT", "ICMP_TYPE", "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID", "DNS_QUERY_TYPE", "DNS_TTL_ANSWER", "FTP_COMMAND_RET_CODE"]
assert len(FEATURES) == 43

# proportions grossierement inspirees du dataset, classes rares gonflees
PROPS = {"Benign": 0.80, "Exploits": 0.06, "Fuzzers": 0.045, "Generic": 0.035,
         "Reconnaissance": 0.025, "DoS": 0.015, "Analysis": 0.007,
         "Backdoor": 0.007, "Shellcode": 0.004, "Worms": 0.002}


def make(rows, seed=42, dup_rate=0.01):
    rng = np.random.default_rng(seed)
    cls = rng.choice(list(PROPS), size=rows, p=np.array(list(PROPS.values())))
    k = np.array([list(PROPS).index(c) for c in cls])      # 0..9, signal par classe
    df = pd.DataFrame(index=range(rows))
    df["IPV4_SRC_ADDR"] = [f"59.166.0.{i}" for i in rng.integers(0, 20, rows)]
    df["IPV4_DST_ADDR"] = [f"149.171.126.{i}" for i in rng.integers(0, 20, rows)]
    df["L4_SRC_PORT"] = rng.integers(1024, 65535, rows)
    df["L4_DST_PORT"] = rng.choice([80, 53, 21, 25, 111, 443], rows)
    df["PROTOCOL"] = rng.choice([6, 17, 1], rows, p=[0.8, 0.18, 0.02])
    df["L7_PROTO"] = rng.choice([0.0, 7.0, 5.0, 1.0, 7.178], rows, p=[0.6, 0.2, 0.1, 0.09, 0.01])
    df["IN_PKTS"] = rng.poisson(3 + 2 * k)
    df["OUT_PKTS"] = rng.poisson(2 + (k % 4))
    df["IN_BYTES"] = df["IN_PKTS"] * rng.integers(40, 200 + 60 * k)
    df["OUT_BYTES"] = df["OUT_PKTS"] * rng.integers(40, 300, rows)
    df["TCP_FLAGS"] = rng.choice([27, 31, 30, 2, 0], rows) + (k > 0) * rng.choice([0, 4], rows)
    df["CLIENT_TCP_FLAGS"] = df["TCP_FLAGS"] & 0b11011
    df["SERVER_TCP_FLAGS"] = df["TCP_FLAGS"] & 0b10111
    dur = np.where(rng.random(rows) < 0.93, 0, rng.integers(1, 4294965, rows))
    df["FLOW_DURATION_MILLISECONDS"] = dur
    df["DURATION_IN"] = np.where(dur > 0, rng.integers(0, 1000, rows), 0)
    df["DURATION_OUT"] = np.where(dur > 0, rng.integers(0, 1000, rows), 0)
    df["MIN_TTL"] = rng.choice([31, 32, 62, 254], rows)
    df["MAX_TTL"] = df["MIN_TTL"] + (k == 1)
    df["LONGEST_FLOW_PKT"] = rng.integers(40, 1500, rows)
    df["SHORTEST_FLOW_PKT"] = np.minimum(df["LONGEST_FLOW_PKT"], rng.integers(40, 100, rows))
    df["MIN_IP_PKT_LEN"] = df["SHORTEST_FLOW_PKT"]
    df["MAX_IP_PKT_LEN"] = df["LONGEST_FLOW_PKT"]                 # redondance reelle (R1)
    df["SRC_TO_DST_SECOND_BYTES"] = df["IN_BYTES"] * rng.uniform(0.5, 2, rows)
    df["DST_TO_SRC_SECOND_BYTES"] = df["OUT_BYTES"] * rng.uniform(0.5, 2, rows)
    df["RETRANSMITTED_IN_PKTS"] = rng.poisson(0.1 + 0.2 * (k == 2))
    df["RETRANSMITTED_IN_BYTES"] = df["RETRANSMITTED_IN_PKTS"] * 60
    df["RETRANSMITTED_OUT_PKTS"] = rng.poisson(0.1, rows)
    df["RETRANSMITTED_OUT_BYTES"] = df["RETRANSMITTED_OUT_PKTS"] * 60
    df["SRC_TO_DST_AVG_THROUGHPUT"] = df["IN_BYTES"] * 8 * rng.uniform(1, 100, rows)
    df["DST_TO_SRC_AVG_THROUGHPUT"] = df["OUT_BYTES"] * 8 * rng.uniform(1, 100, rows)
    for c in ["NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
              "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
              "NUM_PKTS_1024_TO_1514_BYTES"]:
        df[c] = rng.poisson(1 + (k % 3), rows)
    df["TCP_WIN_MAX_IN"] = rng.choice([0, 8192, 16383, 65535], rows)
    df["TCP_WIN_MAX_OUT"] = rng.choice([0, 8192, 16383, 65535], rows)
    df["ICMP_TYPE"] = np.where(df["PROTOCOL"] == 1, rng.choice([0, 2048], rows), 0)
    df["ICMP_IPV4_TYPE"] = df["ICMP_TYPE"] // 256
    df["DNS_QUERY_ID"] = np.where(df["L4_DST_PORT"] == 53, rng.integers(0, 65535, rows), 0)
    df["DNS_QUERY_TYPE"] = np.where(df["L4_DST_PORT"] == 53, 1, 0)
    df["DNS_TTL_ANSWER"] = np.where(df["L4_DST_PORT"] == 53, rng.integers(0, 86400, rows), 0)
    df["FTP_COMMAND_RET_CODE"] = np.where(df["L4_DST_PORT"] == 21, 230, 0)
    df = df[FEATURES]
    df["Label"] = (cls != "Benign").astype(int)
    df["Attack"] = cls
    # doublons : memes 43 variables, parfois une autre classe d'attaque (comme le vrai)
    n_dup = int(rows * dup_rate)
    src = rng.choice(np.where(df["Label"] == 1)[0], n_dup)
    dup = df.iloc[src].copy()
    dup["Attack"] = rng.choice([c for c in PROPS if c != "Benign"], n_dup)
    return pd.concat([df, dup], ignore_index=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    out = make(a.rows, a.seed)
    out.to_csv(a.output, index=False)
    print(f"{len(out)} lignes, {out.shape[1]} colonnes -> {a.output}")
    print(out["Attack"].value_counts().to_string())
