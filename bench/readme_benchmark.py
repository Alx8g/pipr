#!/usr/bin/env python3

import hashlib
import lzma
import os
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

COMMIT = "464f56e8c887cda6b61e407bb5b5038fef4aeab6"
EXTENSIONS = {".cpp", ".hpp", ".swift", ".py", ".json", ".md"}
EPOCH = 1_700_000_000
ROUNDS = 3


def write_corpus(repo, root):
    corpus = root / "corpus"
    corpus.mkdir()
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", COMMIT], cwd=repo, text=True
    ).splitlines()
    count = 0
    payload = 0
    for name in names:
        if Path(name).suffix.lower() not in EXTENSIONS:
            continue
        data = subprocess.check_output(["git", "show", f"{COMMIT}:{name}"], cwd=repo)
        out = corpus / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        os.chmod(out, 0o644)
        count += 1
        payload += len(data)
    for directory in sorted(p for p in corpus.rglob("*") if p.is_dir()):
        os.chmod(directory, 0o755)
    os.chmod(corpus, 0o755)
    for path in sorted(corpus.rglob("*")):
        os.utime(path, (EPOCH, EPOCH))
    os.utime(corpus, (EPOCH, EPOCH))

    tarpath = root / "corpus.tar"
    with tarfile.open(tarpath, "w") as tf:
        for path in sorted(corpus.rglob("*")):
            arcname = str(path.relative_to(root))
            info = tf.gettarinfo(str(path), arcname=arcname)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = EPOCH
            if path.is_file():
                with open(path, "rb") as fh:
                    tf.addfile(info, fh)
            else:
                tf.addfile(info)
    os.utime(tarpath, (EPOCH, EPOCH))
    return count, payload, tarpath


def tool_specs(pipr, tarpath):
    specs = [
        {
            "name": "pipr fast",
            "cmd": [str(pipr), "c", "-q", "-T", "1", "--mode", "fast", str(tarpath), "{out}"],
            "file": "pipr-fast.pipr",
            "kind": "pipr",
        },
        {
            "name": "pipr auto",
            "cmd": [str(pipr), "c", "-q", "-T", "1", "--mode", "auto", str(tarpath), "{out}"],
            "file": "pipr-auto.pipr",
            "kind": "pipr",
        },
        {
            "name": "pipr smallest",
            "cmd": [str(pipr), "c", "-q", "-T", "1", "--mode", "smallest", str(tarpath), "{out}"],
            "file": "pipr-smallest.pipr",
            "kind": "pipr",
        },
        {
            "name": "zip",
            "cmd": ["zip", "-q", "-X", "{out}", "corpus.tar"],
            "file": "zip.zip",
            "kind": "zip",
        },
        {
            "name": "gzip",
            "cmd": ["gzip", "-c", str(tarpath)],
            "file": "gzip.gz",
            "kind": "gzip",
            "stdout": True,
        },
    ]
    if shutil.which("zstd"):
        specs.append({
            "name": "zstd",
            "cmd": ["zstd", "-q", "-c", str(tarpath)],
            "file": "zstd.zst",
            "kind": "zstd",
            "stdout": True,
        })
    if shutil.which("xz"):
        specs.append({
            "name": "xz",
            "cmd": ["xz", "-c", str(tarpath)],
            "file": "xz.xz",
            "kind": "xz",
            "stdout": True,
        })
    return specs


def run_round(spec, out, cwd):
    cmd = [part.format(out=str(out)) for part in spec["cmd"]]
    start = time.perf_counter()
    if spec.get("stdout"):
        with open(out, "wb") as fh:
            proc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.PIPE)
    else:
        proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"{spec['name']} failed: {proc.stderr.decode(errors='replace')}")
    return elapsed


def roundtrip_bytes(spec, artifact, pipr, work):
    kind = spec["kind"]
    if kind == "pipr":
        out = work / (spec["file"] + ".roundtrip.tar")
        subprocess.run(
            [str(pipr), "d", "-q", str(artifact), str(out)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return out.read_bytes()
    if kind == "zip":
        with zipfile.ZipFile(artifact) as zf:
            return zf.read("corpus.tar")
    if kind == "gzip":
        import gzip
        return gzip.decompress(artifact.read_bytes())
    if kind == "zstd":
        return subprocess.check_output(["zstd", "-q", "-dc", str(artifact)])
    if kind == "xz":
        return lzma.decompress(artifact.read_bytes())
    raise ValueError(kind)


def main():
    repo = Path(__file__).resolve().parents[1]
    pipr = repo / "pipr"
    if not pipr.is_file():
        raise SystemExit("build ./pipr first, for example with: make")
    if not shutil.which("zip") or not shutil.which("gzip"):
        raise SystemExit("zip and gzip are required for the comparison")

    with tempfile.TemporaryDirectory(prefix="pipr-readme-benchmark-") as tmp:
        work = Path(tmp)
        count, payload, tarpath = write_corpus(repo, work)
        input_bytes = tarpath.stat().st_size
        input_sha = hashlib.sha256(tarpath.read_bytes()).hexdigest()
        specs = tool_specs(pipr, tarpath)
        rows = []
        final_artifacts = {}

        for spec in specs:
            times = []
            sizes = []
            artifacts = []
            for round_number in range(1, ROUNDS + 1):
                out = work / f"r{round_number}-{spec['file']}"
                times.append(run_round(spec, out, work))
                sizes.append(out.stat().st_size)
                artifacts.append(out)
            if len(set(sizes)) != 1:
                raise RuntimeError(f"{spec['name']} output size varied: {sizes}")
            artifact = artifacts[-1]
            final_artifacts[spec["name"]] = artifact
            median = statistics.median(times)
            restored = roundtrip_bytes(spec, artifact, pipr, work)
            if hashlib.sha256(restored).hexdigest() != input_sha or len(restored) != input_bytes:
                raise RuntimeError(f"{spec['name']} round trip mismatch")
            rows.append({
                "name": spec["name"],
                "bytes": sizes[0],
                "ratio": 100.0 * sizes[0] / input_bytes,
                "median": median,
                "speed": input_bytes / median / (1024 * 1024),
                "times": times,
            })

        print(f"commit: {COMMIT}")
        print(f"files: {count}")
        print(f"payload bytes: {payload}")
        print(f"input bytes: {input_bytes}")
        print(f"input sha256: {input_sha}")
        print()
        print("| tool | output bytes | output/input | median seconds | MiB/s |")
        print("|---|---:|---:|---:|---:|")
        for row in rows:
            print(
                f"| {row['name']} | {row['bytes']:,} | {row['ratio']:.2f}% | "
                f"{row['median']:.6f} | {row['speed']:.3f} |"
            )
        print()
        print("all round trips verified byte for byte")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
