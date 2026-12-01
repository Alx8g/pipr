#!/bin/sh
# Install a verified pipr release binary on macOS arm64 or Linux x86_64.
# The script downloads the binary and SHA256SUMS.txt into a temporary directory,
# checks the exact release asset hash, and only then moves it into place.
set -eu

repo="https://github.com/Alx8g/pipr"
version=${PIPR_VERSION:-}
install_dir=${PIPR_INSTALL_DIR:-}
base_url=${PIPR_RELEASE_BASE_URL:-}

usage() {
    cat <<'USAGE'
Usage: install.sh [--version VERSION] [--install-dir DIR] [--base-url URL]

Installs the latest pipr release, or VERSION when given. VERSION may be written
with or without the leading v. The default destination is ~/.local/bin.
PIPR_VERSION, PIPR_INSTALL_DIR, and PIPR_RELEASE_BASE_URL provide the same
settings through the environment.
USAGE
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] || { echo "install.sh: missing value for --version" >&2; exit 2; }
            version=$2
            shift 2
            ;;
        --install-dir)
            [ $# -ge 2 ] || { echo "install.sh: missing value for --install-dir" >&2; exit 2; }
            install_dir=$2
            shift 2
            ;;
        --base-url)
            [ $# -ge 2 ] || { echo "install.sh: missing value for --base-url" >&2; exit 2; }
            base_url=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "install.sh: unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

os=$(uname -s 2>/dev/null || printf unknown)
arch=$(uname -m 2>/dev/null || printf unknown)
case "$os/$arch" in
    Darwin/arm64)
        asset=pipr-macos-arm64
        ;;
    Linux/x86_64|Linux/amd64)
        asset=pipr-linux-x86_64
        ;;
    *)
        echo "install.sh: unsupported operating system or architecture: $os/$arch" >&2
        exit 1
        ;;
esac

if [ -z "$install_dir" ]; then
    install_dir=$HOME/.local/bin
fi

if [ -n "$base_url" ]; then
    release_base=${base_url%/}
elif [ -n "$version" ]; then
    clean_version=${version#v}
    release_base="$repo/releases/download/v$clean_version"
else
    release_base="$repo/releases/latest/download"
fi

if command -v curl >/dev/null 2>&1; then
    fetch() {
        curl -fL --retry 3 --connect-timeout 20 -o "$2" "$1"
    }
elif command -v wget >/dev/null 2>&1; then
    fetch() {
        wget -O "$2" "$1"
    }
else
    echo "install.sh: curl or wget is required" >&2
    exit 1
fi

if command -v shasum >/dev/null 2>&1; then
    hash_file() {
        shasum -a 256 "$1" | awk '{print $1}'
    }
elif command -v sha256sum >/dev/null 2>&1; then
    hash_file() {
        sha256sum "$1" | awk '{print $1}'
    }
else
    echo "install.sh: shasum or sha256sum is required" >&2
    exit 1
fi

tmpdir=$(mktemp -d 2>/dev/null || mktemp -d -t pipr-install)
trap 'rm -rf "$tmpdir"' EXIT HUP INT TERM

binary_tmp="$tmpdir/$asset"
sums_tmp="$tmpdir/SHA256SUMS.txt"

if ! fetch "$release_base/$asset" "$binary_tmp"; then
    echo "install.sh: could not download release asset $asset" >&2
    exit 1
fi
if [ ! -s "$binary_tmp" ]; then
    echo "install.sh: downloaded release asset is empty" >&2
    exit 1
fi
if ! fetch "$release_base/SHA256SUMS.txt" "$sums_tmp"; then
    echo "install.sh: could not download SHA256SUMS.txt" >&2
    exit 1
fi
if [ ! -s "$sums_tmp" ]; then
    echo "install.sh: SHA256SUMS.txt is empty" >&2
    exit 1
fi

line_count=$(awk -v asset="$asset" '$2 == asset { count++ } END { print count + 0 }' "$sums_tmp")
if [ "$line_count" != "1" ]; then
    echo "install.sh: SHA256SUMS.txt does not contain exactly one entry for $asset" >&2
    exit 1
fi
expected=$(awk -v asset="$asset" '$2 == asset { print $1 }' "$sums_tmp")
case "$expected" in
    [0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]) ;;
    *)
        echo "install.sh: checksum for $asset is not lowercase SHA-256" >&2
        exit 1
        ;;
esac
if [ ${#expected} -ne 64 ]; then
    echo "install.sh: checksum for $asset is not lowercase SHA-256" >&2
    exit 1
fi
actual=$(hash_file "$binary_tmp")
if [ "$actual" != "$expected" ]; then
    echo "install.sh: SHA-256 verification failed for $asset; installation stopped" >&2
    exit 1
fi

if ! mkdir -p "$install_dir"; then
    echo "install.sh: cannot create install directory: $install_dir" >&2
    exit 1
fi

target="$install_dir/pipr"
staging="$install_dir/.pipr-install-$$"
trap 'rm -rf "$tmpdir"; rm -f "$staging"' EXIT HUP INT TERM
if ! cp "$binary_tmp" "$staging"; then
    echo "install.sh: cannot copy verified binary into $install_dir" >&2
    exit 1
fi
chmod 755 "$staging"
if ! mv -f "$staging" "$target"; then
    echo "install.sh: cannot install $target" >&2
    exit 1
fi

printf 'pipr installed to %s\n' "$target"
printf 'verified sha256 %s\n' "$actual"
