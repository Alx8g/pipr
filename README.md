# pipr

pipr is a private way to pack files before sharing them. It turns files and folders into one `.pipr` file you can send with the apps you already use. Add a password if you want. Documents and source files can be much smaller than a zip.

Open the [pipr browser app](https://alx8g.github.io/pipr/) to pack or open files. There is no account and nothing to install. pipr does not upload your files. Packing and opening happen on your device. Browser packing supports up to 1 GB or 4,096 files at once, with or without a password.

Native Mac, Linux, and Windows programs are available from [GitHub Releases](https://github.com/Alx8g/pipr/releases). To run your own browser copy, see the [self hosting guide](docs/self-hosting.md).

## Quick start

### Browser app

Drop files into the [browser app](https://alx8g.github.io/pipr/) to pack them, or drop in a `.pipr` file to open it. If you use a password, send it in a separate message.

### Quick install

macOS arm64 and Linux x86_64:

```sh
curl -fsSL https://raw.githubusercontent.com/Alx8g/pipr/main/install.sh | sh
```

Windows x86_64:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/Alx8g/pipr/main/install.ps1 | iex"
```

The installer downloads the newest release asset and `SHA256SUMS.txt`, checks the binary hash first, and installs only a verified file. Set `PIPR_VERSION` such as `v0.6.0` to choose a release. Set `PIPR_INSTALL_DIR` to choose the install directory. The default paths are `~/.local/bin/pipr` on macOS and Linux, and `%LOCALAPPDATA%\pipr\bin\pipr.exe` on Windows.

### Download release binaries by hand

Get assets from [GitHub Releases](https://github.com/Alx8g/pipr/releases) and verify them against `SHA256SUMS.txt`.

* macOS DMG: `pipr-macos-arm64.dmg`
* macOS arm64: `pipr-macos-arm64`
* Linux x86_64: `pipr-linux-x86_64`
* Windows x86_64: `pipr-windows-x86_64.exe`

Make a macOS or Linux command line binary executable before use, for example:

```sh
chmod +x pipr-linux-x86_64
```

The Windows program is a native x86_64 executable. It uses only standard Windows system libraries at runtime.

### Build from source

macOS command line builds require Xcode; app builds also require Pillow. Linux builds require a C++20 compiler plus libarchive and zlib development files. Windows builds use MSYS2 with the MinGW x86_64 GCC toolchain. On Ubuntu:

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

Measured on 2 December 2026 with a MacBook Pro using an Apple M1 Pro, 10 CPU cores, 32 GB of memory, and macOS 27.3.

* Input: deterministic tar snapshot of 128 tracked C++, Swift, Python, JSON, and Markdown files from commit `464f56e8c887cda6b61e407bb5b5038fef4aeab6`
* Size: `corpus.tar`, exactly 6,205,440 bytes, SHA256 `83fe4bdf070bebb3e01a2288937177a057a63ca080291fdec33d5b28abb05ffb`; payload bytes before tar framing were 6,092,160
* Method: one worker for every tool; pipr used `-T 1`; other tools used normal single stream defaults
* Timing: median wall clock over three runs; output bytes exact; speeds rounded; every artifact restored byte for byte

| tool | output bytes | output/input | median seconds | MiB/s |
|---|---:|---:|---:|---:|
| pipr fast | 780,937 | 12.58% | 0.357576 | 16.550 |
| pipr auto | 589,462 | 9.50% | 18.573289 | 0.319 |
| pipr smallest | 589,462 | 9.50% | 17.318524 | 0.342 |
| zip | 1,271,624 | 20.49% | 0.139050 | 42.560 |
| gzip | 1,270,419 | 20.47% | 0.122521 | 48.301 |
| zstd | 1,187,800 | 19.14% | 0.028831 | 205.266 |
| xz | 812,816 | 13.10% | 1.802928 | 3.282 |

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
