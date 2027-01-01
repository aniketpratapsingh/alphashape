#!/usr/bin/env bash
# cibuildwheel before-all step for the manylinux wheels: build the native dependencies once
# per container with vcpkg (static, PIC, release only) and install ccache.
#
# Inputs (environment): VCPKG_COMMIT (the vcpkg revision the Windows jobs use), GITHUB_WORKSPACE
# (so the binary cache and ccache directories can sit on the host, where actions/cache sees them).
set -euxo pipefail

# Where the packages are declared: the same list the Windows jobs build, without the test and
# GPU entries.
PACKAGES=(eigen3 "ceres[eigensparse]" "proj[core,tiff]" libjpeg-turbo libpng tiff zlib curl sqlite3)
TRIPLET=x64-linux-wheel
VCPKG_DIR=/opt/vcpkg

dnf install -y zip unzip tar perl-IPC-Cmd perl-Time-Piece autoconf automake libtool pkgconfig \
    epel-release
dnf install -y ccache || echo "ccache unavailable; building without it"

host_ws="/host${GITHUB_WORKSPACE:-}"
if [ -n "${GITHUB_WORKSPACE:-}" ] && [ -d "$host_ws" ]; then
    export VCPKG_DEFAULT_BINARY_CACHE="$host_ws/.vcpkg-bincache"
    mkdir -p "$VCPKG_DEFAULT_BINARY_CACHE"
fi

if [ ! -d "$VCPKG_DIR/.git" ]; then
    git init "$VCPKG_DIR"
    git -C "$VCPKG_DIR" remote add origin https://github.com/microsoft/vcpkg.git
fi
git -C "$VCPKG_DIR" fetch --depth 1 origin "${VCPKG_COMMIT:-master}"
git -C "$VCPKG_DIR" checkout --force FETCH_HEAD
"$VCPKG_DIR/bootstrap-vcpkg.sh" -disableMetrics

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
"$VCPKG_DIR/vcpkg" install --triplet "$TRIPLET" \
    --overlay-triplets="$repo/.github/vcpkg-triplets" \
    --overlay-ports="$repo/.github/vcpkg-overlays" \
    "${PACKAGES[@]}"

test -f "$VCPKG_DIR/installed/$TRIPLET/share/proj/proj.db"
