#!/usr/bin/env python3
"""Cost breakdown for v9 NCTR dumps (members with forms, GIF pixel records).
usage: costbreak2.py <orig> <cost.bin> <dump.log>"""
import struct, sys, collections, os
orig = open(sys.argv[1], "rb").read()
raw = open(sys.argv[2], "rb").read()
members = []
forms = []
for line in open(sys.argv[3]):
    a = line.split()
    if line.startswith("MEMBER "):
        members.append(tuple(int(x) for x in a[1:6]))
    elif line.startswith("MEMBERFORM"):
        forms.append((int(a[1]), int(a[2]), int(a[3])))
recs = []
for i in range(0, len(raw) - 8, 9):
    pos, cls = struct.unpack_from("<IB", raw, i)
    c = struct.unpack_from("<f", raw, i + 5)[0]
    recs.append((pos, cls, c))
# keep the last run: last record with pos 0 and cls 0
start = 0
for i in range(1, len(recs)):
    if recs[i][0] == 0 and recs[i][1] in (0, 255):
        start = i
recs = recs[start:]


def zipname(lo):
    if orig[lo:lo + 4] != b"PK\x03\x04":
        return "?"
    nl = struct.unpack_from("<H", orig, lo + 26)[0]
    return orig[lo + 30:lo + 30 + nl].decode("latin1")


ext = [os.path.splitext(zipname(m[0]))[1].lower() or "noext" for m in members]
form_of = {mi: (f, n) for mi, f, n in forms}
queue = []  # (member index, stored count)
for mi in range(len(members)):
    f, n = form_of.get(mi, (0, members[mi][3]))
    queue.append((mi, f, n))
agg = collections.Counter()
cnt = collections.Counter()
qi = 0
left = queue[0][2] if queue else 0
last_gif = None
for pos, cls, c in recs:
    if cls == 7 or cls == 6:
        while qi < len(queue) and left == 0:
            qi += 1
            left = queue[qi][2] if qi < len(queue) else 0
        if qi < len(queue):
            mi, f, n = queue[qi]
            key = ("gifskel" if f == 2 else "member") + ext[mi]
            if f == 2:
                last_gif = mi
            left -= 1
        else:
            key = "stored?"
    elif cls == 10:
        key = "gifpix(member)" if qi < len(queue) and left == 0 and queue[qi][1] == 2 else "gifpix(other)"
    elif cls == 0:
        key = "residual"
    else:
        key = "nctr-cls%d" % cls
    agg[key] += c
    cnt[key] += 1
tot = sum(agg.values())
print("total %.0f bytes" % (tot / 8))
for k, v in sorted(agg.items(), key=lambda x: -x[1]):
    print("%-24s n=%8d bytes=%9.0f bpb=%.3f" % (k, cnt[k], v / 8, v / max(cnt[k], 1)))
