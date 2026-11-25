#!/bin/sh
# Reproducible local PGO build for the fixeddirect encoder benchmark.
# Requires llvm-profdata (for example from Homebrew LLVM) and writes the
# benchmark-trained optimized binary to target-pgo-use/release/pipr.
set -eu

cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
PGO_DIR=${PGO_DIR:-$ROOT/pgo-data}
GEN_DIR=${GEN_DIR:-$ROOT/target-pgo-gen}
USE_DIR=${USE_DIR:-$ROOT/target-pgo-use}
INPUT=${PGO_INPUT:-$ROOT/one_mib.bin}
LLVM_PROFDATA=${LLVM_PROFDATA:-/opt/homebrew/opt/llvm/bin/llvm-profdata}

rm -rf "$PGO_DIR" "$GEN_DIR" "$USE_DIR"
mkdir -p "$PGO_DIR"
RUSTFLAGS="-C target-cpu=native -C profile-generate=$PGO_DIR" \
  CARGO_TARGET_DIR="$GEN_DIR" cargo build --release
"$GEN_DIR/release/pipr" c "$INPUT" /dev/null >/dev/null 2>/dev/null
"$LLVM_PROFDATA" merge -sparse "$PGO_DIR"/*.profraw -o "$PGO_DIR/pipr.profdata"
RUSTFLAGS="-C target-cpu=native -C profile-use=$PGO_DIR/pipr.profdata" \
  CARGO_TARGET_DIR="$USE_DIR" cargo build --release
printf '%s\n' "$USE_DIR/release/pipr"
