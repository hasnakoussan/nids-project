# uint32 audit: ae_normal_v1_raw.csv
rows: 500,000

## SRC_TO_DST_AVG_THROUGHPUT  (vs IN_BYTES)
quantiles: q0.5=11,664,000, q0.9=41,392,000, q0.99=299,264,000, q0.999=304,960,000, q0.9999=2,307,876,800, q1.0=4,264,832,000
value == IN_BYTES * 8000 (flow <= 1 ms): 377,203 (75.44%)
value >= 2^31: 52;  >= 4e9: 6

IN_BYTES * 8000 >= 2^32 (overflow possible): 144
confirmed wrap-around (value == IN_BYTES*8000 mod 2^32): 24

log10 histogram (bins 0..10): [0, 0, 0, 4, 322, 10127, 223567, 241554, 24316, 105]

## DST_TO_SRC_AVG_THROUGHPUT  (vs OUT_BYTES)
quantiles: q0.5=14,984,000, q0.9=292,624,000, q0.99=719,408,000, q0.999=3,693,840,720, q0.9999=4,216,152,704, q1.0=4,293,392,000
value == OUT_BYTES * 8000 (flow <= 1 ms): 372,380 (74.48%)
value >= 2^31: 1,350;  >= 4e9: 262

OUT_BYTES * 8000 >= 2^32 (overflow possible): 13,302
confirmed wrap-around (value == OUT_BYTES*8000 mod 2^32): 5,464

log10 histogram (bins 0..10): [0, 0, 0, 6, 78, 6315, 193166, 167251, 127244, 2295]

## DNS_TTL_ANSWER
quantiles: q0.5=0, q0.9=60, q0.99=60, q0.999=10,706, q0.9999=10,706, q1.0=4,186,983,290
> 2^31-1 (invalid per RFC 2181): 2

> 7 days (604,800 s): 33
most frequent values: 0x422112, 60x75391, 10,706x1286, 10,705x1175, 851,973x28, 86,400x2, 35,429x1, 3,352,446,962x1, 11,309,747x1, 4,117,923x1, 14,087,696x1, 4,186,983,290x1
values > 86,400 (1 day): 851,973x28, 3,352,446,962x1, 11,309,747x1, 4,117,923x1, 14,087,696x1, 4,186,983,290x1
