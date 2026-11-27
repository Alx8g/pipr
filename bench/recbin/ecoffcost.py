#!/usr/bin/env python3
"""Per-section cost for Alpha ECOFF images inside a file, from a pipr cost dump.
usage: ecoffcost.py <orig> <cost.bin> <offset> <size> [<offset> <size>...]"""
import struct, sys, collections
orig = open(sys.argv[1], "rb").read()
raw = open(sys.argv[2], "rb").read()
cost = {}
for i in range(0, len(raw) - 8, 9):
    pos, cls = struct.unpack_from("<IB", raw, i)
    c = struct.unpack_from("<f", raw, i + 5)[0]
    if cls not in (0, 255):
        continue
    if pos in cost:
        break
    cost[pos] = c
agg = collections.Counter()
cnt = collections.Counter()
args = list(map(int, sys.argv[3:]))
for off, size in zip(args[0::2], args[1::2]):
    e = orig[off:off + size]
    magic, nscns, timdat, symptr, nsyms, opthdr, flags = struct.unpack_from("<HHIQIHH", e, 0)
    print("magic %#x nscns %d symptr %d nsyms %d opthdr %d" % (magic, nscns, symptr, nsyms, opthdr))
    hdr_end = 24 + opthdr + 64 * nscns
    spans = [(0, hdr_end, "(headers)")]
    for k in range(nscns):
        so = 24 + opthdr + 64 * k
        name = e[so:so + 8].split(b"\0")[0].decode("latin1")
        paddr, vaddr, ssize, scnptr, relptr, lnnoptr, nreloc, nlnno, sflags = struct.unpack_from("<QQQQQQHHI", e, so + 8)
        if scnptr and ssize:
            spans.append((scnptr, scnptr + ssize, name))
        if relptr and nreloc:
            spans.append((relptr, relptr + nreloc * 16, "(reloc)"))
    if symptr:
        spans.append((symptr, size, "(symtab)"))
    spans.sort()
    covered = [False] * size
    for s0, s1, name in spans:
        for p in range(max(0, s0), min(size, s1)):
            if covered[p]:
                continue
            covered[p] = True
            agg[name] += cost.get(off + p, 0)
            cnt[name] += 1
    for p in range(size):
        if not covered[p]:
            agg["(gap)"] += cost.get(off + p, 0)
            cnt["(gap)"] += 1
tot = sum(agg.values())
print("total %.0f bytes over %d" % (tot / 8, sum(cnt.values())))
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print("%-12s n=%7d bytes=%8.0f bpb=%.3f" % (k, cnt[k], v / 8, v / max(1, cnt[k])))
