"""Audit of suspicious large values in NF-UNSW-NB15-v2 (R3 for R1).

Checks SRC_TO_DST_AVG_THROUGHPUT, DST_TO_SRC_AVG_THROUGHPUT and DNS_TTL_ANSWER.

Hypotheses tested:
  * Throughput = bytes * 8000 when the flow lasts <= 1 ms (duration floored to
    1 ms, result in bit/s), stored as uint32 -> values >= 2^32 wrap around
    (bytes * 8000 mod 2^32) and become small, normal-looking values.
  * DNS_TTL_ANSWER above 2^31 - 1 is invalid (RFC 2181 section 8: such TTLs
    must be treated as 0).

Usage:
    python check_uint32_values.py <input.csv> <output_dir>

Works on the 500k Benign sample or the full dataset. If an `Attack` column is
present, counts are also broken down by class. Needs numpy and pandas.
"""
import os
import sys

import numpy as np
import pandas as pd

U32 = 2 ** 32
I31 = 2 ** 31 - 1
PAIRS = [("SRC_TO_DST_AVG_THROUGHPUT", "IN_BYTES"),
         ("DST_TO_SRC_AVG_THROUGHPUT", "OUT_BYTES")]
CONTEXT = ["IN_BYTES", "OUT_BYTES", "IN_PKTS", "OUT_PKTS",
           "DURATION_IN", "DURATION_OUT", "FLOW_DURATION_MILLISECONDS",
           "PROTOCOL", "L4_SRC_PORT", "L4_DST_PORT", "L7_PROTO",
           "DNS_QUERY_TYPE", "Label", "Attack", "row_id"]
QUANTILES = [0.5, 0.9, 0.99, 0.999, 0.9999, 1.0]


def by_class(df, mask):
    if "Attack" not in df.columns:
        return ""
    counts = df.loc[mask, "Attack"].value_counts()
    return "  by Attack: " + ", ".join(f"{k}={v}" for k, v in counts.items()) + "\n"


def main(path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    header = pd.read_csv(path, nrows=0).columns
    wanted = [c for c in dict.fromkeys(
        [p for pair in PAIRS for p in pair] + ["DNS_TTL_ANSWER"] + CONTEXT)
        if c in header]
    df = pd.read_csv(path, usecols=wanted)
    ctx = [c for c in wanted if c in df.columns]
    lines = [f"# uint32 audit: {os.path.basename(path)}",
             f"rows: {len(df):,}", ""]

    suspect_any = np.zeros(len(df), dtype=bool)
    for tp, b in PAIRS:
        s, bits_1ms = df[tp], df[b].astype(np.int64) * 8000
        is_1ms = s == bits_1ms                          # exact bytes*8000
        overflow = bits_1ms >= U32                      # would not fit in uint32
        wrapped = overflow & (s == bits_1ms % U32)      # wrapped around
        big = s >= 2 ** 31
        lines += [f"## {tp}  (vs {b})",
                  "quantiles: " + ", ".join(f"q{q}={s.quantile(q):,.0f}" for q in QUANTILES),
                  f"value == {b} * 8000 (flow <= 1 ms): {is_1ms.sum():,} ({is_1ms.mean():.2%})",
                  f"value >= 2^31: {big.sum():,};  >= 4e9: {(s >= 4e9).sum():,}",
                  by_class(df, big).rstrip(),
                  f"{b} * 8000 >= 2^32 (overflow possible): {overflow.sum():,}",
                  f"confirmed wrap-around (value == {b}*8000 mod 2^32): {wrapped.sum():,}",
                  by_class(df, wrapped).rstrip(),
                  "log10 histogram (bins 0..10): " + str(
                      np.histogram(np.log10(s[s > 0]), bins=range(0, 11))[0].tolist()),
                  ""]
        df[f"{tp}__is_1ms"] = is_1ms
        df[f"{tp}__wrapped"] = wrapped
        suspect_any |= big | wrapped

    ttl = df["DNS_TTL_ANSWER"]
    invalid = ttl > I31
    over_week = ttl > 7 * 86400
    lines += ["## DNS_TTL_ANSWER",
              "quantiles: " + ", ".join(f"q{q}={ttl.quantile(q):,.0f}" for q in QUANTILES),
              f"> 2^31-1 (invalid per RFC 2181): {invalid.sum():,}",
              by_class(df, invalid).rstrip(),
              f"> 7 days (604,800 s): {over_week.sum():,}",
              "most frequent values: " + ", ".join(
                  f"{v:,}x{n}" for v, n in ttl.value_counts().head(12).items()),
              "values > 86,400 (1 day): " + ", ".join(
                  f"{v:,}x{n}" for v, n in ttl[ttl > 86400].value_counts().items()),
              ""]

    flags = [c for c in df.columns if "__" in c]
    df.loc[suspect_any, ctx + [tp for tp, _ in PAIRS] + flags].to_csv(
        os.path.join(out_dir, "rows_throughput_suspect.csv"))
    df.loc[ttl > 86400, ctx + ["DNS_TTL_ANSWER"]].to_csv(
        os.path.join(out_dir, "rows_dns_ttl_suspect.csv"))

    report = "\n".join(l for l in lines if l is not None)
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report + "\n")
    print(report)
    print(f"\nWritten to {out_dir}/ : report.md, rows_throughput_suspect.csv, rows_dns_ttl_suspect.csv")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
