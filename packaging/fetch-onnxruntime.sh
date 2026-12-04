#!/usr/bin/env bash
# Download the pinned ONNX Runtime 1.18.1 CPU build (the official Microsoft.ML.OnnxRuntime NuGet
# package, verified by SHA-256) and extract the native library plus its licence texts.
#
# usage: fetch-onnxruntime.sh <linux|macos|windows> <output-dir>
#
# The library keeps a name the engine's loader accepts (src/common/algorithm/ml/onnx_loader.cpp):
#   linux   libonnxruntime.so.1.18.1
#   macos   libonnxruntime.1.18.1.dylib
#   windows onnxruntime.dll
# ORT-LICENSE.txt and ORT-ThirdPartyNotices.txt land beside it (MIT licence + bundled notices).
set -euo pipefail

platform=${1:?usage: fetch-onnxruntime.sh <linux|macos|windows> <output-dir>}
out=${2:?usage: fetch-onnxruntime.sh <linux|macos|windows> <output-dir>}
version=1.18.1
sha256=e1fdeb5359407c948569905b4eb76af50b8bdb38b2bd3f2ad6516fe4a7186d6a

case "$platform" in
    linux)   member=runtimes/linux-x64/native/libonnxruntime.so;     final=libonnxruntime.so.$version ;;
    macos)   member=runtimes/osx-arm64/native/libonnxruntime.dylib;  final=libonnxruntime.$version.dylib ;;
    windows) member=runtimes/win-x64/native/onnxruntime.dll;         final=onnxruntime.dll ;;
    *) echo "unknown platform: $platform" >&2; exit 2 ;;
esac

mkdir -p "$out"
nupkg="$out/ort.nupkg"
curl -fsSL --retry 5 --retry-delay 5 -o "$nupkg" \
    "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/$version"
if command -v sha256sum >/dev/null 2>&1; then
    echo "$sha256  $nupkg" | sha256sum -c -
else
    echo "$sha256  $nupkg" | shasum -a 256 -c -
fi

listing=$(unzip -Z1 "$nupkg")
echo "$listing" | grep -E '^(LICENSE|ThirdPartyNotices|runtimes/.*/native/)' || true
unzip -p "$nupkg" "$member" > "$out/$final"
license=$(echo "$listing" | grep -iE '^LICENSE(\.txt|\.md)?$' | head -n 1 || true)
notices=$(echo "$listing" | grep -iE '^ThirdPartyNotices(\.txt|\.md)?$' | head -n 1 || true)
[ -n "$license" ] || { echo "error: no LICENSE in the nupkg" >&2; exit 1; }
unzip -p "$nupkg" "$license" > "$out/ORT-LICENSE.txt"
if [ -n "$notices" ]; then
    unzip -p "$nupkg" "$notices" > "$out/ORT-ThirdPartyNotices.txt"
else
    cp "$out/ORT-LICENSE.txt" "$out/ORT-ThirdPartyNotices.txt"
fi
rm -f "$nupkg"
test -s "$out/$final" && test -s "$out/ORT-LICENSE.txt"
ls -l "$out"
