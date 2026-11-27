#!/usr/bin/env python3
"""GIF LZW exact re-encode with decoder-mirrored clear threshold X and block size B."""
import sys, os, collections


def parse_gif(d):
    if d[:6] not in (b"GIF87a", b"GIF89a"):
        return None
    p = 13
    pk = d[10]
    if pk & 0x80:
        p += 3 * (1 << ((pk & 7) + 1))
    images = []
    while p < len(d):
        b = d[p]
        if b == 0x21:
            p += 2
            while d[p]:
                p += d[p] + 1
            p += 1
        elif b == 0x2C:
            iw, ih, ipk = d[p + 5] | d[p + 6] << 8, d[p + 7] | d[p + 8] << 8, d[p + 9]
            p += 10
            if ipk & 0x80:
                p += 3 * (1 << ((ipk & 7) + 1))
            mcs = d[p]
            p += 1
            blocks = []
            data = bytearray()
            while d[p]:
                blocks.append(d[p])
                data += d[p + 1:p + 1 + d[p]]
                p += d[p] + 1
            p += 1
            images.append((iw, ih, ipk, mcs, blocks, bytes(data)))
        elif b == 0x3B:
            p += 1
            break
        else:
            return None
    return images, len(d) - p


def lzw_decode(data, mcs):
    clear = 1 << mcs
    eoi = clear + 1
    bitpos = 0
    nbits = len(data) * 8
    codes = []
    out = bytearray()
    dic = [bytes([i]) for i in range(clear)] + [b"", b""]
    D = eoi + 1
    width = mcs + 1
    prev = None
    while bitpos + width <= nbits:
        v = 0
        for i in range(width):
            v |= ((data[(bitpos + i) >> 3] >> ((bitpos + i) & 7)) & 1) << i
        bitpos += width
        codes.append((v, width))
        if v == clear:
            dic = dic[:clear + 2]
            D = eoi + 1
            width = mcs + 1
            prev = None
            continue
        if v == eoi:
            return codes, bytes(out), bitpos
        if prev is None:
            if v >= D:
                return None
            s = dic[v]
        else:
            if v < D:
                s = dic[v]
                e = prev + s[:1]
            elif v == D and D < 4096:
                s = prev + prev[:1]
                e = s
            else:
                return None
            if D < 4096:
                dic.append(e)
                D += 1
                if D == (1 << width) and width < 12:
                    width += 1
        out += s
        prev = s
    return None


def lzw_encode(pix, mcs, first_clear, X):
    clear = 1 << mcs
    eoi = clear + 1
    codes = []
    D = eoi + 1
    width = mcs + 1
    first = True
    enc = {}
    nxt = eoi + 1

    def emit(c):
        nonlocal D, width, first
        codes.append((c, width))
        if c == clear:
            D = eoi + 1; width = mcs + 1; first = True
            return
        if first:
            first = False
            return
        if D < 4096:
            D += 1
            if D == (1 << width) and width < 12:
                width += 1

    if first_clear:
        emit(clear)
    i = 0
    n = len(pix)
    while i < n:
        # greedy longest match from i using encoder dict
        code = pix[i]
        j = i + 1
        while j < n:
            k = enc.get((code, pix[j]))
            if k is None:
                break
            code = k
            j += 1
        emit(code)
        if j < n:
            if X and D == X:
                emit(clear)
                enc = {}
                nxt = eoi + 1
            elif nxt < 4096:
                enc[(code, pix[j])] = nxt
                nxt += 1
        i = j
    emit(eoi)
    return codes


def main():
    stat = collections.Counter()
    tot = collections.Counter()
    for dp, dn, fn in os.walk(sys.argv[1]):
        for f in sorted(fn):
            if not f.lower().endswith(".gif"):
                continue
            d = open(os.path.join(dp, f), "rb").read()
            g = parse_gif(d)
            if not g:
                stat["parsefail"] += 1
                continue
            ims, trail = g
            for (iw, ih, ipk, mcs, blocks, data) in ims:
                r = lzw_decode(data, mcs)
                if r is None:
                    stat["decfail"] += 1
                    continue
                codes, pix, bitpos = r
                clear = 1 << mcs
                # derive X: decoder dict size at the first non-initial clear
                X = 0
                Dd = clear + 2
                first = True
                for c, w in codes:
                    if c == clear:
                        if not (Dd == clear + 2 and first):
                            X = Dd
                            break
                        Dd = clear + 2; first = True
                        continue
                    if first:
                        first = False
                    elif Dd < 4096:
                        Dd += 1
                e = lzw_encode(pix, mcs, codes[0][0] == clear, X)
                ok = e == codes
                B = blocks[0]
                blk_ok = all(b == B for b in blocks[:-1]) and blocks[-1] <= B
                pad_ok = bitpos <= len(data) * 8 and (len(data) * 8 - bitpos) < 8
                padbits = 0
                if pad_ok and bitpos < len(data) * 8:
                    padbits = data[-1] >> (bitpos & 7)
                key = ("enc" if ok else "ENCFAIL") + ("" if blk_ok else "-BLK") + ("" if pad_ok else "-LEN") + ("" if padbits == 0 else "-PAD")
                stat[key] += 1
                tot[key] += len(data)
                if key != "enc":
                    print(f, key, "X", X, "B", B, blocks[-3:], len(data) * 8 - bitpos, padbits)
    print(stat, tot)


main()
