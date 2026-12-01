# pipr

pipr is a fast lossless archiver that creates compact `.pipr` archives, optionally encrypted to hide filenames and metadata. Use the [browser app](https://alx8g.github.io/pipr/) for local creation and extraction with zero install and zero upload, or get binaries from [GitHub Releases](https://github.com/Alx8g/pipr/releases).

## Quick start

### Browser app

Open the [browser app](https://alx8g.github.io/pipr/) and drop in files to send or a `.pipr` archive to extract. Everything runs locally in the browser; nothing is uploaded. To run your own copy, see the [self hosting guide](docs/self-hosting.md).

### Download release binaries

Get assets from [GitHub Releases](https://github.com/Alx8g/pipr/releases) and verify them against `SHA256SUMS.txt`.

* macOS DMG: `pipr-macos-arm64.dmg`
* macOS arm64: `pipr-macos-arm64`
* Linux x86_64: `pipr-linux-x86_64`

Make a command line binary executable before use, for example:

```sh
chmod +x pipr-linux-x86_64
```

A native Windows build is not currently published. Windows users can use the browser extractor.

### Build from source

macOS command line builds require Xcode; app builds also require Pillow. Linux builds require a C++20 compiler plus libarchive and zlib development files. On Ubuntu:

```sh
sudo apt-get install libarchive-dev zlib1g-dev
```

The native integration suite also uses the `zip` and `unzip` command line tools:

```sh
sudo apt-get install zip unzip
```

Clone:

```sh
git clone https://github.com/Alx8g/pipr.git
cd pipr
```

Build the command line binary:

```sh
make
```

Or build the portable command line binary:

```sh
make PORTABLE=1
```

Build the macOS app and disk image:

```sh
make dmg
```

Build outputs include `./pipr`, `build/pipr.app`, and `build/pipr-macos-arm64.dmg`.

## Common CLI examples

Compress a file or directory:

```sh
pipr c documents documents.pipr
```

Compression uses `fast` by default. Choose a compression mode explicitly when needed:

```sh
pipr c --mode fast documents fast.pipr
pipr c --mode auto documents auto.pipr
pipr c --mode smallest documents smallest.pipr
```

Encrypt with a password prompt:

```sh
pipr c --encrypt documents secret.pipr
```

For automation, read the password from standard input:

```sh
printf '%s\n' "$PIPR_PASSWORD" | pipr c --encrypt --password-stdin documents secret.pipr
```

Extract:

```sh
pipr d documents.pipr extracted
```

Verify or inspect:

```sh
pipr --version
pipr t documents.pipr
pipr l documents.pipr
```

Convert to ZIP:

```sh
pipr tozip documents.pipr documents.zip
```

Encrypted input requires `--plaintext-zip` because the ZIP copy is not encrypted:

```sh
pipr tozip --plaintext-zip secret.pipr documents.zip
```

## Benchmarks

Measured on 28 November 2026 with a MacBook Pro using an Apple M1 Pro, 10 CPU cores, 32 GB of memory, and macOS 27.3.

* Input: deterministic tar snapshot of 128 tracked C++, Swift, Python, JSON, and Markdown files from commit `464f56e8c887cda6b61e407bb5b5038fef4aeab6`
* Size: `corpus.tar`, exactly 6,205,440 bytes, SHA256 `83fe4bdf070bebb3e01a2288937177a057a63ca080291fdec33d5b28abb05ffb`; payload bytes before tar framing were 6,092,160
* Method: one worker for every tool; pipr used `-T 1`; other tools used normal single stream defaults
* Timing: median wall clock over three runs; output bytes exact; speeds rounded; every artifact restored byte for byte

| tool | output bytes | output/input | median seconds | MiB/s |
|---|---:|---:|---:|---:|
| pipr fast | 794,371 | 12.80% | 0.757644 | 7.811 |
| pipr auto | 589,462 | 9.50% | 19.617926 | 0.302 |
| pipr smallest | 589,462 | 9.50% | 21.033219 | 0.281 |
| zip | 1,271,624 | 20.49% | 0.140534 | 42.111 |
| gzip | 1,270,419 | 20.47% | 0.122483 | 48.316 |
| zstd | 1,187,800 | 19.14% | 0.022958 | 257.771 |
| xz | 812,816 | 13.10% | 1.448106 | 4.087 |

Tool versions were zip 3.0, Apple gzip 487.60.2, zstd 1.5.7, and xz 5.8.4. `pipr auto` and `pipr smallest` resolved to the same backend on this input and produced byte identical archives. These are local measurements, not guaranteed performance.

Reproduce with one command:

```sh
make && python3 bench/readme_benchmark.py
```

The script rebuilds the deterministic input in a temporary directory, runs three rounds per tool, prints the table, and verifies every round trip. zip and gzip are required; zstd and xz are included when installed.

## Repository layout

* `native/`: command line archiver, compression engines, format code, and native tests
* `app/`: macOS app, Finder Services, and Quick Look integration
* `web/`: browser app and WebAssembly codec source
* `bench/`: benchmark and integration input scripts
* `docs/`: public format specifications, compatibility policy, threat model, and self hosting guide

Useful checks:

```sh
make test
make test-aesgcm
make test-web
```

`make test` runs the native integration suite. `make test-aesgcm` checks encryption interoperability. `make test-web` builds and tests the browser decoder; it requires Node and Emscripten. Generated decoder files are not committed.

## Encryption and format

Encrypted archives use the PPRX container. Passwords are stretched with scrypt (`N = 2^17`, `r = 8`, `p = 1`, about 128 MiB), and the inner PPR2 archive is encrypted with chunked AES 256 GCM. Filenames, sizes, timestamps, and other metadata are hidden without the password; total ciphertext length remains visible.

The 48 byte PPRX header is authenticated as associated data. Version 2 also binds every chunk index, length, and final chunk marker, so tampering, reordering, duplication, or truncation is detected. The password is never stored. Unencrypted PPR2 archives carry SHA256 and CRC32 integrity checks.

Public format references and security notes live in the documentation:

* [PPR2 archive container](docs/formats/PPR2.md)
* [PSLD solid payload](docs/formats/PSLD.md)
* [PPRX encrypted container](docs/formats/PPRX.md)
* [Compatibility and freeze policy](docs/compatibility.md)
* [Threat model and known limitations](docs/threat-model.md)
* [Security policy](SECURITY.md)

## License

MIT. See [LICENSE](LICENSE).
