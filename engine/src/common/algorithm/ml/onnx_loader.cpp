#include "common/algorithm/ml/onnx_loader.hpp"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <system_error>

#include "base/platform/dynamic_library.hpp"
#include "base/platform/env.hpp"
#include "base/platform/paths.hpp"

#ifndef ALPHASHAPE_ML_TOOLS_DIR
#define ALPHASHAPE_ML_TOOLS_DIR ""
#endif

namespace alphashape::ml {

namespace {

namespace fs = std::filesystem;

#if defined(_WIN32)
constexpr const char* kLibraryPrefix = "onnxruntime";
constexpr const char* kLibrarySuffix = ".dll";
#elif defined(__APPLE__)
constexpr const char* kLibraryPrefix = "libonnxruntime";
constexpr const char* kLibrarySuffix = ".dylib";
#else
constexpr const char* kLibraryPrefix = "libonnxruntime.so.1";
constexpr const char* kLibrarySuffix = "";
#endif

bool starts_with(const std::string& text, const std::string& prefix) {
    return text.size() >= prefix.size() && text.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/// Files in `dir` named like the platform's ONNX Runtime library (a version
/// suffix is allowed), newest-looking name first. The provider side libraries
/// (libonnxruntime_providers_*) are not the runtime and are skipped.
void collect_in_directory(const fs::path& dir, std::vector<std::string>& out) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return;
    }
    std::vector<std::string> found;
    for (fs::directory_iterator it(dir, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        const std::string name = platform::path_to_utf8(it->path().filename());
        if (!starts_with(name, kLibraryPrefix) || !ends_with(name, kLibrarySuffix)) {
            continue;
        }
        if (name.find("providers") != std::string::npos) {
            continue;
        }
        found.push_back(platform::path_to_utf8(it->path()));
    }
    std::sort(found.begin(), found.end(), std::greater<>());
    out.insert(out.end(), found.begin(), found.end());
}

void collect_tool_trees(const fs::path& root, std::vector<std::string>& out) {
    std::error_code ec;
    if (root.empty() || !fs::is_directory(root, ec)) {
        return;
    }
    std::vector<fs::path> versions;
    for (fs::directory_iterator it(root, fs::directory_options::skip_permission_denied, ec), end;
         !ec && it != end; it.increment(ec)) {
        if (it->is_directory(ec)) {
            versions.push_back(it->path());
        }
    }
    std::sort(versions.begin(), versions.end(), std::greater<>());
    for (const fs::path& version : versions) {
        collect_in_directory(version / "lib", out);
        collect_in_directory(version / "bin", out);
    }
}

std::string env_override() {
    const char* value = std::getenv("ALPHASHAPE_ORT_LIB");
    return value != nullptr ? std::string(value) : std::string();
}

}  // namespace

OnnxLoader::OnnxLoader() = default;

OnnxLoader::~OnnxLoader() {
    if (env_ != nullptr && api_ != nullptr) {
        api_->fn<ort::FnRelease<ort::OrtEnv>>(ort::OrtApi::ReleaseEnv)(env_);
        env_ = nullptr;
    }
    api_ = nullptr;
    library_.reset();
}

std::vector<std::string> OnnxLoader::bundled_directories(const std::string& image_dir) {
    std::vector<std::string> out;
    if (image_dir.empty()) {
        return out;
    }
    const fs::path base = platform::path_from_utf8(image_dir);
    // d/ (Windows, flat installs), macOS Frameworks from MacOS/ and from
    // Resources/python/, bin/../lib, Debian's lib/python3/dist-packages ->
    // lib/alphashape, and an onnxruntime subdirectory.
    for (const char* rel : {"", "../Frameworks", "../../Frameworks", "../lib", "../lib/alphashape",
                            "../../alphashape", "onnxruntime"}) {
        fs::path dir = (base / rel).lexically_normal();
        if (!dir.has_filename()) {
            dir = dir.parent_path();  // "d/" -> "d": no trailing separator
        }
        out.push_back(platform::path_to_utf8(dir));
    }
    return out;
}

std::vector<std::string> OnnxLoader::candidate_paths() {
    std::vector<std::string> out;
    const std::string override_path = env_override();
    if (!override_path.empty()) {
        out.push_back(override_path);
        return out;
    }
    // The copy shipped with the package, next to the image holding this code. dladdr names the
    // main executable as it was invoked (possibly just "alphashape-cli"), so a relative answer
    // falls back to the executable's own absolute path.
    {
        std::string image = platform::module_path(reinterpret_cast<const void*>(&env_override));
        if (image.empty() || !platform::path_from_utf8(image).is_absolute()) {
            image = platform::executable_path();
        }
        if (!image.empty()) {
            std::error_code canonical_ec;
            const fs::path real = fs::weakly_canonical(platform::path_from_utf8(image), canonical_ec);
            const fs::path dir = (canonical_ec ? platform::path_from_utf8(image) : real).parent_path();
            for (const std::string& candidate : bundled_directories(platform::path_to_utf8(dir))) {
                collect_in_directory(platform::path_from_utf8(candidate), out);
            }
        }
    }
#if defined(_WIN32)
    // A bare name loads from System32 only (see platform::DynamicLibrary); the
    // private copies below are tried by absolute path.
    out.emplace_back("onnxruntime.dll");
#elif defined(__APPLE__)
    out.emplace_back("libonnxruntime.dylib");
    collect_in_directory("/opt/homebrew/lib", out);
    collect_in_directory("/usr/local/lib", out);
#else
    for (const char* dir : {"/usr/lib/x86_64-linux-gnu", "/usr/lib/aarch64-linux-gnu", "/usr/lib64",
                            "/usr/lib", "/usr/local/lib", "/opt/onnxruntime/lib"}) {
        collect_in_directory(dir, out);
    }
    out.emplace_back("libonnxruntime.so.1");
#endif
    const std::string tools = ALPHASHAPE_ML_TOOLS_DIR;
    if (!tools.empty()) {
        collect_tool_trees(tools, out);
    }
    std::error_code ec;
    collect_tool_trees(fs::current_path(ec) / "tools" / "onnxruntime", out);
    return out;
}

void OnnxLoader::open_library() {
    const std::vector<std::string> candidates = candidate_paths();
    std::string failures;
    for (const std::string& path : candidates) {
        std::string error;
        platform::DynamicLibrary lib = platform::DynamicLibrary::open(path, &error);
        if (!lib.is_open()) {
            failures += "\n  " + path + ": " + (error.empty() ? "cannot open" : error);
            continue;
        }
        std::string symbol_error;
        void* sym = lib.symbol("OrtGetApiBase", &symbol_error);
        if (sym == nullptr) {
            failures += "\n  " + path + ": no OrtGetApiBase symbol";
            continue;
        }
        const ort::OrtApiBase* base = reinterpret_cast<ort::GetApiBaseFn>(sym)();
        if (base == nullptr || base->GetApi == nullptr) {
            failures += "\n  " + path + ": OrtGetApiBase returned nothing";
            continue;
        }
        const ort::OrtApi* api = nullptr;
        std::uint32_t version = ort::kMaxApiVersion;
        for (; version >= ort::kMinApiVersion; --version) {
            api = base->GetApi(version);
            if (api != nullptr) {
                break;
            }
        }
        if (api == nullptr) {
            failures += "\n  " + path + ": supports no ONNX Runtime API between " +
                        std::to_string(ort::kMinApiVersion) + " and " +
                        std::to_string(ort::kMaxApiVersion);
            continue;
        }
        ort::OrtEnv* env = nullptr;
        ort::OrtStatus* status = api->fn<ort::FnCreateEnv>(ort::OrtApi::CreateEnv)(
            ort::kLoggingWarning, "alphashape", &env);
        if (status != nullptr) {
            const char* message =
                api->fn<ort::FnGetErrorMessage>(ort::OrtApi::GetErrorMessage)(status);
            failures += "\n  " + path + ": cannot create the runtime environment: " +
                        (message != nullptr ? message : "unknown error");
            api->fn<ort::FnRelease<ort::OrtStatus>>(ort::OrtApi::ReleaseStatus)(status);
            continue;
        }
        library_ = std::make_unique<platform::DynamicLibrary>(std::move(lib));
        api_ = api;
        env_ = env;
        api_version_ = version;
        path_ = path;
        if (base->GetVersionString != nullptr) {
            const char* text = base->GetVersionString();
            version_string_ = text != nullptr ? text : "";
        }
        reason_.clear();
        return;
    }
    reason_ = "ONNX Runtime was not found; the AI features are off. Set ALPHASHAPE_ORT_LIB to the "
              "library file to enable them. Paths tried:";
    reason_ += failures.empty() ? "\n  (none)" : failures;
}

std::shared_ptr<OnnxLoader> OnnxLoader::load() {
    std::shared_ptr<OnnxLoader> loader(new OnnxLoader());
    loader->open_library();
    return loader;
}

std::shared_ptr<OnnxLoader> OnnxLoader::shared() {
    // Heap-allocated and never destroyed: ONNX Runtime owns threads that must not
    // be torn down by static destruction order at process exit.
    static const std::shared_ptr<OnnxLoader>* const instance =
        new std::shared_ptr<OnnxLoader>(load());
    return *instance;
}

}  // namespace alphashape::ml
