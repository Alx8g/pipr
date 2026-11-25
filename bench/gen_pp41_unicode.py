#!/usr/bin/env python3
r"""Generate rustmixer/src/pp41_unicode_tables.rs.

Python's Unicode regex token `\w` is `str.isalnum()` plus underscore, and
`str.isalnum()` is Unicode category L* or N*.  The PP41 Rust tokenizer freezes
those classes as range tables so compression does not depend on a regex crate,
the host Rust Unicode version, or the host Python installation at decode time.
The frozen table used for the integrated measurements was generated with Python
unicodedata 17.0.0.
"""

import unicodedata


def ranges(pred):
    out = []
    start = prev = None
    for cp in range(0x110000):
        ok = pred(chr(cp))
        if ok and start is None:
            start = prev = cp
        elif ok:
            prev = cp
        elif start is not None:
            out.append((start, prev))
            start = prev = None
    if start is not None:
        out.append((start, prev))
    return out


def emit(name, rs):
    print(f"pub(crate) const {name}: &[(u32, u32)] = &[")
    for a, b in rs:
        print(f"    (0x{a:x}, 0x{b:x}),")
    print("];\n")


word = ranges(lambda c: c.isalnum() or c == "_")
decimal = ranges(lambda c: c.isdecimal())
print(f"// Generated from Python unicodedata {unicodedata.unidata_version}")
emit("PY_WORD_RANGES", word)
emit("PY_DECIMAL_RANGES", decimal)
print(f"// counts {len(word)} {len(decimal)}")
