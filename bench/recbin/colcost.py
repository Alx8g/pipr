#!/usr/bin/env python3
"""Per-column cost of a pipr cost dump (plain compress_block records, cls 255).
usage: colcost.py <cost.bin> <record_len> [start_offset]"""
import struct, sys, collections
raw = open(sys.argv[1], "rb").read()
R = int(sys.argv[2])
off0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0
recs = []
for i in range(0, len(raw) - 8, 9):
    pos, cls = struct.unpack_from("<IB", raw, i)
    c = struct.unpack_from("<f", raw, i + 5)[0]
    recs.append((pos, cls, c))
start = 0
for i in range(1, len(recs)):
    if recs[i][0] == 0:
        start = i
recs = recs[start:]
col = collections.Counter()
cnt = collections.Counter()
tot = 0.0
quart = [0.0] * 4
n = len(recs)
for k, (pos, cls, c) in enumerate(recs):
    if pos < off0:
        continue
    j = (pos - off0) % R
    col[j] += c
    cnt[j] += 1
    tot += c
    quart[min(3, k * 4 // n)] += c
print("total bytes %.1f over %d records, %.4f bits/record" % (tot / 8, n // R, tot / max(1, n // R)))
print("quarters (bytes):", " ".join("%.0f" % (q / 8) for q in quart))
for j in range(R):
    print("col %3d  bytes=%9.1f  bits/rec=%.4f" % (j, col[j] / 8, col[j] / max(cnt[j], 1)))
