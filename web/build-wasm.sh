#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

EMPP=${EMPP:-/opt/homebrew/bin/em++}
if [ ! -x "$EMPP" ]; then
    EMPP=$(command -v em++ || true)
fi
if [ -z "$EMPP" ]; then
    echo "error: em++ not found" >&2
    exit 1
fi

"$EMPP" \
    -O2 -std=c++20 -fno-rtti -fexceptions -ffp-contract=off \
    -Wno-shift-count-overflow -Wno-tautological-constant-out-of-range-compare \
    native/pipr_wasm.cpp \
    -o web/pipr_decoder.js \
    -sMODULARIZE=1 \
    -sEXPORT_ES6=1 \
    -sEXPORT_NAME=createPiprDecoder \
    -sALLOW_MEMORY_GROWTH=1 \
    -sINITIAL_MEMORY=33554432 \
    -sMAXIMUM_MEMORY=1073741824 \
    -sENVIRONMENT='web,worker,node' \
    '-sEXPORTED_FUNCTIONS=_malloc,_free,_pipr_wasm_scrypt,_pipr_wasm_compress_fast,_pipr_wasm_compress_fast_block,_pipr_wasm_decompress_fast_block,_pipr_wasm_crc32_begin,_pipr_wasm_crc32_update,_pipr_wasm_crc32_value,_pipr_wasm_sha256_begin,_pipr_wasm_sha256_update,_pipr_wasm_sha256_final,_pipr_wasm_decode,_pipr_wasm_result_ptr,_pipr_wasm_result_len,_pipr_wasm_result_meta_ptr,_pipr_wasm_result_meta_len,_pipr_wasm_last_error_ptr,_pipr_wasm_free_result' \
    "-sEXPORTED_RUNTIME_METHODS=['HEAPU8']"

js_bytes=$(wc -c < web/pipr_decoder.js | tr -d ' ')
wasm_bytes=$(wc -c < web/pipr_decoder.wasm | tr -d ' ')
printf 'web/pipr_decoder.js   %s bytes\n' "$js_bytes"
printf 'web/pipr_decoder.wasm %s bytes\n' "$wasm_bytes"
