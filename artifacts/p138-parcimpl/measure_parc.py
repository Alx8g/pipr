#!/usr/bin/env python3
"""Self-driving, resumable PIPRPARC measurement harness for mission p138.

Every completed phase is appended to journal.jsonl before the next phase starts.
Rerunning the script skips phases whose output artifact still has the recorded
SHA-256.  A nonblocking flock prevents two concurrent harness instances; the
lock automatically disappears if the agent/process dies.
"""
import fcntl
import filecmp
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

WORK = Path('/tmp/p138-parcimpl-work')
RUN = WORK / 'measurements'
JOURNAL = RUN / 'journal.jsonl'
LOCK = RUN / 'measure.lock'
BIN = Path('/tmp/p138-parcimpl/rustmixer/target/release/pipr')

LEAN1M = Path('/tmp/p30-lean1m.bin')
INPUTS = {
    'lean10m': Path('/tmp/p30-lean10m.bin'),
    'enwik10m': Path('/tmp/p22-gen/genbench/corpus/enwik8-10mb.bin'),
}
CHUNK_SIZES = [1 << 20, 2 << 20, 4 << 20]
WORKERS = 4
MEM_BUDGET_MIB = 1536
WORKER_MEM_MIB = 384
EXPECTED_LEAN1M_SIZE = 111_512
EXPECTED_LEAN1M_SHA = 'de753c7f7ce6c035c4cec670fc2d5d176584b342b8eca965ba97df0d5a0fd265'
EXPECTED_LEAN10M_RAW_SIZE = 835_418  # raw payload anchor 835,401 + 17-byte canonical container
EXPECTED_LEAN10M_SHA = None


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def append_journal(entry):
    entry = dict(entry)
    entry['timestamp'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    with open(JOURNAL, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, sort_keys=True) + '\n')
        f.flush()
        os.fsync(f.fileno())


def read_journal():
    entries = []
    if JOURNAL.exists():
        with open(JOURNAL, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        entries.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return entries


def parse_time_and_codec(stderr_text):
    out = {}
    m = re.search(r'^\s*([0-9.]+)\s+real\s+([0-9.]+)\s+user\s+([0-9.]+)\s+sys\s*$', stderr_text, re.M)
    if m:
        out['wall_seconds'] = float(m.group(1))
        out['user_seconds'] = float(m.group(2))
        out['sys_seconds'] = float(m.group(3))
    for key, pat in [
        ('max_rss_bytes', r'^\s*(\d+)\s+maximum resident set size\s*$'),
        ('peak_memory_bytes', r'^\s*(\d+)\s+peak memory footprint\s*$'),
        ('instructions', r'^\s*(\d+)\s+instructions retired\s*$'),
        ('cycles', r'^\s*(\d+)\s+cycles elapsed\s*$'),
    ]:
        m = re.search(pat, stderr_text, re.M)
        if m:
            out[key] = int(m.group(1))
    # Preserve flat numeric/string codec-summary fields such as compressed=,
    # payload=, chunks=, workers= and representation counts.
    first = stderr_text.splitlines()[0] if stderr_text.splitlines() else ''
    fields = {}
    for token in first.split():
        if '=' in token:
            k, v = token.split('=', 1)
            if re.fullmatch(r'-?[0-9]+', v):
                try:
                    fields[k] = int(v)
                except ValueError:
                    fields[k] = v
            elif re.fullmatch(r'-?[0-9]+\.[0-9]+', v):
                try:
                    fields[k] = float(v)
                except ValueError:
                    fields[k] = v
            else:
                fields[k] = v
    out['codec_fields'] = fields
    return out


def run_phase(key, phase, argv, input_path, output_path, compare_input=False, expected_size=None, expected_sha=None):
    output_path = Path(output_path)
    input_path = Path(input_path)
    prior = None
    for e in reversed(read_journal()):
        if e.get('key') == key and e.get('phase') == phase and e.get('status') == 'done':
            prior = e
            break
    if prior and output_path.exists() and prior.get('output_sha256') == sha256(output_path):
        print(f'SKIP {key}/{phase}', flush=True)
        return prior

    if output_path.exists():
        output_path.unlink()
    log_base = RUN / f'{key}.{phase}'
    cmd = ['/usr/bin/nice', '-n', '19', '/usr/bin/time', '-l'] + [str(x) for x in argv]
    start = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    elapsed = time.time() - start
    Path(str(log_base) + '.stdout').write_bytes(proc.stdout)
    stderr_path = Path(str(log_base) + '.stderr')
    stderr_path.write_bytes(proc.stderr)
    text = proc.stderr.decode('utf-8', errors='replace')
    entry = {
        'key': key,
        'phase': phase,
        'argv': [str(x) for x in argv],
        'command_shell': ' '.join(shlex.quote(str(x)) for x in cmd),
        'input': str(input_path),
        'output': str(output_path),
        'returncode': proc.returncode,
        'harness_elapsed_seconds': elapsed,
        'stderr_path': str(stderr_path),
    }
    entry.update(parse_time_and_codec(text))
    if output_path.exists():
        entry['output_bytes'] = output_path.stat().st_size
        entry['output_sha256'] = sha256(output_path)
    if proc.returncode == 0 and output_path.exists():
        if compare_input:
            entry['cmp_exact'] = filecmp.cmp(input_path, output_path, shallow=False)
            if not entry['cmp_exact']:
                entry['status'] = 'cmp_failed'
                append_journal(entry)
                raise RuntimeError(f'{key}/{phase}: decode output does not cmp-exactly match input')
        if expected_size is not None:
            entry['expected_size'] = expected_size
            entry['expected_size_match'] = entry.get('output_bytes') == expected_size
        if expected_sha is not None:
            entry['expected_sha256'] = expected_sha
            entry['expected_sha256_match'] = entry.get('output_sha256') == expected_sha
        entry['status'] = 'done'
    else:
        entry['status'] = 'error'
    append_journal(entry)
    if proc.returncode != 0:
        raise RuntimeError(f'{key}/{phase}: command failed rc={proc.returncode}; see {stderr_path}')
    if not output_path.exists():
        raise RuntimeError(f'{key}/{phase}: command succeeded but output is missing')
    print(f'DONE {key}/{phase} wall={entry.get("wall_seconds")} user={entry.get("user_seconds")} rss={entry.get("max_rss_bytes")}', flush=True)
    return entry


def pipr_encode_canonical(inp, out):
    return [BIN, 'c', '--no-preproc', inp, out]


def pipr_decode_canonical(inp, out):
    return [BIN, 'd', inp, out]


def pipr_encode_parc(inp, out, chunk, workers):
    return [
        BIN, 'c', '--parallel', str(workers),
        '--chunk-size', str(chunk),
        '--candidate-policy', 'raw-store',
        '--parallel-memory-mib', str(MEM_BUDGET_MIB),
        '--worker-memory-mib', str(WORKER_MEM_MIB),
        inp, out,
    ]


def pipr_decode_parc(inp, out, workers):
    return [
        BIN, 'd', '--parallel', str(workers),
        '--parallel-memory-mib', str(MEM_BUDGET_MIB),
        '--worker-memory-mib', str(WORKER_MEM_MIB),
        inp, out,
    ]


def summarize():
    entries = read_journal()
    done = {(e.get('key'), e.get('phase')): e for e in entries if e.get('status') == 'done'}
    rows = []
    for inp in INPUTS:
        enc = done.get((f'{inp}-canonical', 'encode'))
        dec = done.get((f'{inp}-canonical', 'decode'))
        if enc:
            canonical_payload = enc.get('codec_fields', {}).get('payload')
            canonical_bytes = enc.get('output_bytes')
        else:
            canonical_payload = canonical_bytes = None
        for chunk in CHUNK_SIZES:
            key = f'{inp}-parc-c{chunk}-w{WORKERS}'
            pe = done.get((key, 'encode'))
            pd = done.get((key, 'decode'))
            row = {'input': inp, 'chunk': chunk, 'workers': WORKERS}
            for prefix, e in [('canonical_encode', enc), ('canonical_decode', dec), ('parc_encode', pe), ('parc_decode', pd)]:
                if e:
                    for fld in ['wall_seconds', 'user_seconds', 'sys_seconds', 'max_rss_bytes', 'peak_memory_bytes', 'instructions', 'output_bytes']:
                        row[prefix + '_' + fld] = e.get(fld)
            if pe and canonical_payload and pe.get('codec_fields', {}).get('payload') is not None:
                pp = pe['codec_fields']['payload']
                row['payload_inflation_bytes'] = pp - canonical_payload
                row['payload_inflation_pct'] = 100.0 * (pp / canonical_payload - 1.0)
            if pe and canonical_bytes:
                row['container_inflation_bytes'] = pe.get('output_bytes', 0) - canonical_bytes
                row['container_inflation_pct'] = 100.0 * (pe.get('output_bytes', 0) / canonical_bytes - 1.0)
            if pe and enc and pe.get('wall_seconds') and enc.get('wall_seconds'):
                row['encode_wall_speedup'] = enc['wall_seconds'] / pe['wall_seconds']
            if pd and dec and pd.get('wall_seconds') and dec.get('wall_seconds'):
                row['decode_wall_speedup'] = dec['wall_seconds'] / pd['wall_seconds']
            rows.append(row)
    with open(RUN / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, indent=2, sort_keys=True)
    fields = sorted({k for row in rows for k in row})
    with open(RUN / 'summary.tsv', 'w', encoding='utf-8') as f:
        f.write('\t'.join(fields) + '\n')
        for row in rows:
            f.write('\t'.join(str(row.get(k, '')) for k in fields) + '\n')


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lockfile = open(LOCK, 'w')
    try:
        fcntl.flock(lockfile.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('another measurement harness instance holds the lock', file=sys.stderr)
        return 2
    if not BIN.exists():
        print(f'missing release binary: {BIN}', file=sys.stderr)
        return 2
    for p in [LEAN1M, *INPUTS.values()]:
        if not p.exists():
            print(f'missing input: {p}', file=sys.stderr)
            return 2

    # Canonical byte-anchor validation.  --no-preproc is deliberate: on these
    # inputs the canonical default selects RAW anyway, so this is the same
    # canonical single-stream arithmetic operating point without paying for
    # orthogonal whole-file preprocessing candidate exploration.
    key = 'anchor-lean1m-canonical'
    enc = RUN / f'{key}.pipr'
    dec = RUN / f'{key}.out'
    run_phase(key, 'encode', pipr_encode_canonical(LEAN1M, enc), LEAN1M, enc,
              expected_size=EXPECTED_LEAN1M_SIZE, expected_sha=EXPECTED_LEAN1M_SHA)
    run_phase(key, 'decode', pipr_decode_canonical(enc, dec), LEAN1M, dec, compare_input=True)

    for name, inp in INPUTS.items():
        key = f'{name}-canonical'
        enc = RUN / f'{key}.pipr'
        dec = RUN / f'{key}.out'
        expected_size = EXPECTED_LEAN10M_RAW_SIZE if name == 'lean10m' else None
        expected_sha = EXPECTED_LEAN10M_SHA if name == 'lean10m' else None
        run_phase(key, 'encode', pipr_encode_canonical(inp, enc), inp, enc,
                  expected_size=expected_size, expected_sha=expected_sha)
        run_phase(key, 'decode', pipr_decode_canonical(enc, dec), inp, dec, compare_input=True)
        for chunk in CHUNK_SIZES:
            pkey = f'{name}-parc-c{chunk}-w{WORKERS}'
            penc = RUN / f'{pkey}.parc'
            pdec = RUN / f'{pkey}.out'
            run_phase(pkey, 'encode', pipr_encode_parc(inp, penc, chunk, WORKERS), inp, penc)
            run_phase(pkey, 'decode', pipr_decode_parc(penc, pdec, WORKERS), inp, pdec, compare_input=True)

    # Supplemental worker-scaling point.  Repeating 1/2/4-worker sweeps on both
    # 10 MiB inputs would multiply an already hours-long matrix without adding
    # much scheduling information, so use lean1m split into exactly four 256
    # KiB chunks.  That fixed layout gives clean 1/2/4-worker wave scaling at
    # bounded cost while the 10 MiB core matrix above supplies the headline
    # canonical-versus-4-worker measurements.
    scale_chunk = 256 * 1024
    for workers in [1, 2, 4]:
        pkey = f'lean1m-scale-c{scale_chunk}-w{workers}'
        penc = RUN / f'{pkey}.parc'
        pdec = RUN / f'{pkey}.out'
        run_phase(pkey, 'encode', pipr_encode_parc(LEAN1M, penc, scale_chunk, workers), LEAN1M, penc)
        run_phase(pkey, 'decode', pipr_decode_parc(penc, pdec, workers), LEAN1M, pdec, compare_input=True)

    summarize()
    append_journal({'key': 'harness', 'phase': 'complete', 'status': 'done', 'returncode': 0})
    print('MEASUREMENT COMPLETE', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        append_journal({'key': 'harness', 'phase': 'abort', 'status': 'error', 'error': str(exc)})
        print(f'ABORT: {exc}', file=sys.stderr, flush=True)
        sys.exit(1)
