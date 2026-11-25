"""Bitwise equivalence probe for the Rust external-expert hybrid mixer."""

import numpy as np

from matcher import Mixer, prob_to_cumulative
from nzipcore import FREQ_TOTAL
from rustbridge import RustMixerBatch


def main():
    rows, steps = 4, 1000
    rng = np.random.default_rng(0)
    externals = rng.random((rows, steps, 256)).astype(np.float64)
    externals /= externals.sum(axis=2, keepdims=True)
    symbols = rng.integers(0, 256, (rows, steps), dtype=np.uint8)

    pymixers = [Mixer(external=True) for _ in range(rows)]
    rust = RustMixerBatch(rows)
    ext_step = np.empty((rows, 256), dtype=np.float64)
    sym_step = np.empty(rows, dtype=np.uint8)
    ok = True
    for pos in range(steps):
        py_tables = []
        for r in range(rows):
            ext_step[r] = externals[r, pos]
            sym_step[r] = symbols[r, pos]
            py_tables.append(prob_to_cumulative(
                pymixers[r].prob(external=externals[r, pos]), total=FREQ_TOTAL))
        rs_tables = rust.tables_update(ext_step, sym_step, FREQ_TOTAL)
        for r in range(rows):
            pymixers[r].update(int(symbols[r, pos]))
            if not np.array_equal(rs_tables[r].astype(np.int64), py_tables[r]):
                print(f"table mismatch row {r} step {pos}")
                ok = False
                break
        if not ok:
            break
    rust.close()
    print(f"PASS exact probs+tables rows {rows} steps {steps} seed 0" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
