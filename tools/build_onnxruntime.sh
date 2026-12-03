#!/bin/sh
# Builds ONNX Runtime from source into tools/onnxruntime/<version>, where the engine's loader
# (engine/src/common/algorithm/ml/onnx_loader.cpp) looks for a private copy.
#
# You rarely need this: the AI features are optional, and a prebuilt ONNX Runtime
# (https://github.com/microsoft/onnxruntime/releases, the PyPI wheel's native library, or your
# package manager) works just as well -- point ALPHASHAPE_ORT_LIB at the shared library, or
# drop it in one of the loader's search paths. This script is for a machine where no prebuilt
# library exists for the platform. It is documentation first; it has not been run in CI.
#
# ONNX Runtime is MIT licensed (Copyright (c) Microsoft Corporation). The engine does not link
# it, bundle it, or require it: release packages carry no copy.
#
# Needs: git, cmake >= 3.28, a C++17 compiler, python3 (the ORT build driver), ~10 GB of disk and
# about 20 minutes. Usage:
#
#   tools/build_onnxruntime.sh [version] [install-prefix]
#
# Defaults: version 1.18.1, prefix <repo>/tools/onnxruntime/<version>. Environment:
#   ORT_PARALLEL   build jobs (default 2, to leave the machine usable)
#   ORT_SRC_DIR    where the source is cloned (default: a temporary directory next to the prefix)
set -eu

VERSION="${1:-1.18.1}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PREFIX="${2:-$ROOT/tools/onnxruntime/$VERSION}"
SRC="${ORT_SRC_DIR:-$PREFIX.src}"
JOBS="${ORT_PARALLEL:-2}"

if [ -e "$PREFIX/lib" ]; then
    echo "already built: $PREFIX/lib"
    exit 0
fi

if [ ! -d "$SRC/.git" ]; then
    git clone --branch "v$VERSION" --depth 1 --recursive --shallow-submodules \
        https://github.com/microsoft/onnxruntime.git "$SRC"
fi

cd "$SRC"
# MinSizeRel keeps the library small; --build_shared_lib gives libonnxruntime.{so,dylib,dll}.
# The unit tests and the Python bindings are not needed by the engine.
python3 tools/ci_build/build.py \
    --build_dir "$SRC/build" \
    --config MinSizeRel \
    --build_shared_lib \
    --parallel "$JOBS" \
    --skip_tests \
    --cmake_extra_defines CMAKE_INSTALL_PREFIX="$PREFIX" onnxruntime_BUILD_UNIT_TESTS=OFF \
    --update --build

cmake --install "$SRC/build/MinSizeRel" --prefix "$PREFIX"
echo "installed to $PREFIX; the engine finds it in tools/onnxruntime/*/lib, or set ALPHASHAPE_ORT_LIB"
