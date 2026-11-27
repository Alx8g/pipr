#!/usr/bin/env python3
"""Synthetic telemetry table (generality check for the record CM; NOT corpus data).
32-byte records: u32 timestamp (+1000..1010 ms jitter), u16 sensor id cycling 0..11,
u16 sequence (+1 mod 65536), float32 random-walk value, float32 setpoint (rarely
changes), u8 status (mostly 0), u8 flags, 2 pad bytes, u64 cumulative counter
(+ value-dependent increments), 4-byte tag."""
import random, struct, sys
random.seed(12345)
out = bytearray()
ts = 1_600_000_000
seq = 0
val = [20.0 + i for i in range(12)]
setp = [21.5] * 12
cum = 0
n = int(sys.argv[2]) if len(sys.argv) > 2 else 32768
for i in range(n):
    sid = i % 12
    ts += 1000 + random.randint(0, 10)
    seq = (seq + 1) & 0xffff
    val[sid] += random.gauss(0, 0.05)
    if random.random() < 0.002:
        setp[sid] = round(random.uniform(18, 25), 1)
    status = 0 if random.random() < 0.97 else random.randint(1, 5)
    flags = 0x80 | (sid & 7)
    cum += 1 + int(abs(val[sid]))
    out += struct.pack("<IHHffBBxxQ4s", ts & 0xffffffff, sid, seq, val[sid], setp[sid], status, flags, cum, b"TLM1")
open(sys.argv[1], "wb").write(out)
print(len(out))
