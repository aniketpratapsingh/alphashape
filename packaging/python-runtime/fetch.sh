#!/usr/bin/env bash
# Downloads, verifies and unpacks the private Python runtime the packaged GUI ships:
# a python-build-standalone CPython 3.12 "install_only" build (relocatable, with a shared
# libpython). The release and every tarball's SHA-256 are pinned here, from the release's
# SHA256SUMS; bumping Python means changing this file and nothing else.
#
#   fetch.sh <triple> <dest-dir>
#     triple: aarch64-apple-darwin | x86_64-unknown-linux-gnu | x86_64-pc-windows-msvc
#
# Prints the runtime root (the directory holding bin/ or python.exe) on stdout; progress goes to
# stderr. The root's version is 3.12.16.
set -euo pipefail

RELEASE=20261201
VERSION=3.12.16
case "${1:?triple}" in
    aarch64-apple-darwin)
        sha=0e261d16dc690890b864c7e4895dd353b2b90d53177822ad3c16c5949e1417c2 ;;
    x86_64-unknown-linux-gnu)
        sha=ed82eead6b80ced86c75b6c7ecaa204e2dc4cb5b780eea0475f68414595afe55 ;;
    x86_64-pc-windows-msvc)
        sha=67d952ecde2c1e0b8d1ccc2912944e44399a7b6d67e5d23184d63c8ae6e8f4fa ;;
    *) echo "fetch.sh: unknown triple $1" >&2; exit 2 ;;
esac
triple=$1
dest=${2:?dest}
file="cpython-${VERSION}+${RELEASE}-${triple}-install_only.tar.gz"
url="https://github.com/astral-sh/python-build-standalone/releases/download/${RELEASE}/${file//+/%2B}"

mkdir -p "$dest"
dest=$(cd "$dest" && pwd)
curl -fsSL --retry 5 --retry-delay 5 --max-time 600 -o "$dest/runtime.tar.gz" "$url" >&2
if command -v sha256sum >/dev/null 2>&1; then
    actual=$(sha256sum "$dest/runtime.tar.gz" | cut -d' ' -f1)
else
    actual=$(shasum -a 256 "$dest/runtime.tar.gz" | cut -d' ' -f1)
fi
if [ "$actual" != "$sha" ]; then
    echo "fetch.sh: checksum mismatch for $file: got $actual, pinned $sha" >&2
    exit 1
fi
tar -xzf "$dest/runtime.tar.gz" -C "$dest"
rm -f "$dest/runtime.tar.gz"
# The archive's single top-level directory is "python".
[ -d "$dest/python" ] || { echo "fetch.sh: no python/ directory in $file" >&2; exit 1; }
echo "python-build-standalone ${VERSION}+${RELEASE} (${triple}) verified" >&2
echo "$dest/python"
