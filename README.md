# pipr

pipr is a fast, MIT licensed lossless archiver. It creates compact `.pipr` archives with optional encryption that hides filenames and metadata. Recipients can also use the zero upload browser extractor at <https://alexafoot911-web.github.io/pipr/>, which processes archive bytes locally in the browser rather than sending them to a server.

## Install

### GitHub Releases

Prebuilt binaries are published at <https://github.com/alexafoot911-web/pipr/releases> when a release is cut. Use `pipr-macos-arm64` or `pipr-mvp.dmg` for macOS on Apple silicon. Use `pipr-linux-x86_64` for Linux on `x86_64`. Confirm each asset against `SHA256SUMS.txt` before use. Make a downloaded command line binary executable, for example with `chmod +x pipr-linux-x86_64`.

A native Windows build is not part of the current release pipeline. Windows recipients can use the browser extractor.

### Build from source

macOS builds require Xcode. Linux builds require a C++20 compiler plus libarchive and zlib development files. On Ubuntu:

```sh
sudo apt-get install libarchive-dev zlib1g-dev
```

Clone and build the command line tool:

```sh
git clone https://github.com/alexafoot911-web/pipr.git
cd pipr
make
```

Build the portable Linux binary:

```sh
make PORTABLE=1
```

Build the macOS application and disk image:

```sh
make dmg
```

Important outputs are `./pipr`, `build/pipr.app`, and `build/pipr-mvp.dmg`.

Run the native integration suite:

```sh
make test
```

The test target creates deterministic local inputs under `/tmp/pipr2/inputs` unless they already exist. Set `INPUTS_DIR` to use a different location. Run the encryption interoperability tests with:

```sh
make test-aesgcm
```

Build and test the browser decoder:

```sh
make test-web
```

The web tests require Node and Emscripten. `web/pipr_decoder.js` and `web/pipr_decoder.wasm` are generated build products and are not committed.

## Repository layout

- `native/`: command line archiver, compression engines, format code, and native tests
- `app/`: macOS app, Finder Services, and Quick Look integration
- `web/`: local browser extractor and WebAssembly decoder source
- `bench/`: reproducible benchmark and integration input scripts
- `docs/`: charts and design notes

## Benchmarks

These are local measurements from 28 November 2026 on a MacBook Pro with an Apple M1 Pro, 10 CPU cores, 32 GB of memory, and macOS 27.3. The input was a deterministic tar snapshot of 128 tracked C++, Swift, Python, JSON, and Markdown files from commit `464f56e8c887cda6b61e407bb5b5038fef4aeab6`. Payload bytes before tar framing were 6,092,160. The compressed input was `corpus.tar`, exactly 6,205,440 bytes with SHA256 `83fe4bdf070bebb3e01a2288937177a057a63ca080291fdec33d5b28abb05ffb`.

Compression used one worker for every tool. pipr was invoked with `-T 1`; the other tools used their normal single stream defaults. Times are median wall clock values over three runs. Output bytes are exact. Displayed speeds are rounded. Every artifact round tripped byte for byte.

| tool | output bytes | output/input | median seconds | MiB/s |
|---|---:|---:|---:|---:|
| pipr fast | 794,371 | 12.80% | 0.757644 | 7.811 |
| pipr auto | 589,462 | 9.50% | 19.617926 | 0.302 |
| pipr smallest | 589,462 | 9.50% | 21.033219 | 0.281 |
| zip | 1,271,624 | 20.49% | 0.140534 | 42.111 |
| gzip | 1,270,419 | 20.47% | 0.122483 | 48.316 |
| zstd | 1,187,800 | 19.14% | 0.022958 | 257.771 |
| xz | 812,816 | 13.10% | 1.448106 | 4.087 |

Tool versions were zip 3.0, Apple gzip 487.60.2, zstd 1.5.7, and xz 5.8.4. `pipr auto` and `pipr smallest` produced byte identical archives on this input because both resolved to the same backend. Speeds depend on hardware and system load, so treat them as measurements from this machine rather than guaranteed performance.

To reproduce the corpus and measurements:

```sh
make
python3 bench/readme_benchmark.py
```

The script rebuilds the same deterministic input in a temporary directory, runs three rounds per tool, prints the table, and verifies every round trip. It uses zip and gzip, and it includes zstd or xz when those tools are installed.

## CLI usage

Compress a file or directory with automatic routing:

```sh
pipr c documents documents.pipr
```

Choose a compression mode:

```sh
pipr c --mode fast documents fast.pipr
pipr c --mode auto documents auto.pipr
pipr c --mode smallest documents smallest.pipr
```

Encrypt an archive. This prompts for the password:

```sh
pipr c --encrypt documents secret.pipr
```

For automation, pass the password on standard input:

```sh
printf '%s\n' "$PIPR_PASSWORD" | pipr c --encrypt --password-stdin documents secret.pipr
```

Extract an archive:

```sh
pipr d documents.pipr extracted
```

Verify an archive without writing its payload:

```sh
pipr t documents.pipr
```

Inspect archive metadata:

```sh
pipr l documents.pipr
```

Transcode a pipr archive to ZIP:

```sh
pipr tozip documents.pipr documents.zip
```

Encrypted input requires `--plaintext-zip` for this conversion because the resulting ZIP is not encrypted:

```sh
pipr tozip --plaintext-zip secret.pipr documents.zip
```

## Security overview

Encrypted archives use the PPRX container format. The password is stretched with scrypt using `N = 2^17`, `r = 8`, and `p = 1`, a memory hard derivation step using about 128 MiB. Each archive uses a fresh 16 byte salt and 12 byte nonce.

The complete inner PPR2 archive is encrypted with AES 256 GCM. The 48 byte PPRX header is authenticated as associated data, so changes to the declared parameters, plaintext length, ciphertext, or authentication tag are detected. Because encryption covers the complete inner archive, member filenames, sizes, timestamps, and other metadata are not visible without the password. The total ciphertext length remains observable. The password itself is not stored.

Unencrypted PPR2 archives carry SHA256 and CRC32 integrity checks. Use `--encrypt` when confidentiality or authenticated metadata matters.

## License

pipr is available under the MIT license. See [LICENSE](LICENSE).
