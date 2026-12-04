#pragma once

// Run-time loader for ONNX Runtime (WP-15.6).
//
// The engine never links ONNX Runtime: the shared library is opened on demand,
// its OrtGetApiBase entry point is resolved, and an API version between 16 and
// 18 is requested. When the library is absent or too old the loader reports why
// (available() / unavailable_reason()) and the AI features stay off; nothing
// else in the engine is affected.
//
// Search order, first hit wins:
//   1. $ALPHASHAPE_ORT_LIB -- when set it is the only candidate (an explicit
//      override must not silently fall back to some other copy);
//   2. libonnxruntime.so.1* (Linux), libonnxruntime*.dylib (macOS) and
//      onnxruntime.dll (Windows) in the system and the usual install locations;
//   3. tools/onnxruntime/*/lib under the source tree and the working directory.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/algorithm/ml/ort_api.hpp"

namespace alphashape::platform {
class DynamicLibrary;
}

namespace alphashape::ml {

class OnnxLoader {
public:
    ~OnnxLoader();
    OnnxLoader(const OnnxLoader&) = delete;
    OnnxLoader& operator=(const OnnxLoader&) = delete;

    /// Process-wide loader, resolved on first use and kept for the life of the
    /// process (never null; check available()).
    static std::shared_ptr<OnnxLoader> shared();

    /// A fresh search that re-reads ALPHASHAPE_ORT_LIB. Mostly for tests.
    static std::shared_ptr<OnnxLoader> load();

    bool available() const { return api_ != nullptr; }
    /// Empty when available; otherwise the paths tried and why each failed.
    const std::string& unavailable_reason() const { return reason_; }
    const std::string& library_path() const { return path_; }
    std::uint32_t api_version() const { return api_version_; }
    const std::string& version_string() const { return version_string_; }

    /// The function table (null when unavailable) and the process's one OrtEnv.
    const ort::OrtApi* api() const { return api_; }
    ort::OrtEnv* env() const { return env_; }

    /// Candidate library paths in search order (exposed for diagnostics and tests).
    static std::vector<std::string> candidate_paths();

    /// Directories where an installed package keeps its private copy of the
    /// runtime, relative to `image_dir` (the directory of the executable or
    /// Python module that contains the loader), in search order. Pure: no
    /// file system access.
    static std::vector<std::string> bundled_directories(const std::string& image_dir);

private:
    OnnxLoader();
    void open_library();

    std::unique_ptr<platform::DynamicLibrary> library_;
    const ort::OrtApi* api_ = nullptr;
    ort::OrtEnv* env_ = nullptr;
    std::uint32_t api_version_ = 0;
    std::string version_string_;
    std::string path_;
    std::string reason_;
};

}  // namespace alphashape::ml
