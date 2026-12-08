#include "common/algorithm/texture/import_texture.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/core/document.hpp"
#include "image/io/image_io.hpp"

namespace alphashape {
namespace texturing {
namespace {

namespace fs = std::filesystem;

constexpr int kPageSizeMax = 16384;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// '*' matches any run of characters, '?' exactly one.
bool wildcard_match(const std::string& pattern, const std::string& text) {
    std::size_t p = 0;
    std::size_t t = 0;
    std::size_t star = std::string::npos;
    std::size_t mark = 0;
    while (t < text.size()) {
        if (p < pattern.size() && (pattern[p] == '?' || pattern[p] == text[t])) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star = p++;
            mark = t;
        } else if (star != std::string::npos) {
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

/// Accepted extensions for a format name; empty for "" (any), throws for the rest.
std::vector<std::string> extensions_for(const std::string& format) {
    const std::string f = lower(format);
    if (f.empty()) {
        return {};
    }
    if (f == "png") {
        return {"png"};
    }
    if (f == "jpg" || f == "jpeg") {
        return {"jpg", "jpeg"};
    }
    if (f == "tif" || f == "tiff") {
        return {"tif", "tiff"};
    }
    if (f == "exr") {
        throw ValueError("ImportTexture: exr is not available in this build; use png, jpg or tif");
    }
    throw ValueError("ImportTexture: unsupported format '" + format + "'; valid formats: png, jpg, tif");
}

}  // namespace

std::vector<std::string> expand_texture_glob(const std::string& pattern,
                                             const std::vector<std::string>& extensions) {
    const fs::path full(pattern);
    const std::string file_part = full.filename().string();
    const bool has_wildcard = file_part.find_first_of("*?") != std::string::npos;
    std::vector<std::string> out;
    if (!has_wildcard) {
        out.push_back(pattern);
        return out;
    }
    const fs::path dir = full.has_parent_path() ? full.parent_path() : fs::path(".");
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) {
        return out;
    }
    for (const fs::directory_entry& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string name = entry.path().filename().string();
        if (!wildcard_match(file_part, name)) {
            continue;
        }
        if (!extensions.empty()) {
            std::string ext = lower(entry.path().extension().string());
            if (!ext.empty()) {
                ext.erase(0, 1);
            }
            if (std::find(extensions.begin(), extensions.end(), ext) == extensions.end()) {
                continue;
            }
        }
        out.push_back(entry.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace texturing

void ImportTextureTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Image file, or a glob such as tex_*.png, naming the page images."});
    params.declare({"format", ParamType::String, std::string{},
                    "Only accept files of this format (png, jpg or tif). Empty accepts any "
                    "decodable file."});
    params.declare({"page", ParamType::Int, std::int64_t{-1},
                    "Page to replace, or -1 to replace every page in name order."});
}

std::vector<Stage> ImportTextureTask::stages() const {
    return {Stage{"read", 0}};
}

void ImportTextureTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("path is required");
    }
    const std::vector<std::string> extensions =
        texturing::extensions_for(params.get_string("format"));
    const std::int64_t page = params.get_int("page");
    if (page < -1) {
        throw ValueError("ImportTexture: page must be -1 or a page index");
    }

    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ImportTexture needs an active chunk");
    }
    const Mesh& mesh = static_cast<const Chunk*>(chunk)->model();
    if (mesh.uv_faces.empty()) {
        throw ValueError("ImportTexture: the model has no UV layout; run BuildUV first");
    }
    const int page_count = texturing::mesh_page_count(mesh);
    if (page >= page_count) {
        throw ValueError("ImportTexture: page " + std::to_string(page) +
                         " is out of range (the model has " + std::to_string(page_count) +
                         " pages)");
    }

    const std::vector<std::string> files = texturing::expand_texture_glob(path, extensions);
    if (files.empty()) {
        throw ValueError("ImportTexture: no file matches '" + path + "'");
    }
    const std::size_t expected = page >= 0 ? 1U : static_cast<std::size_t>(page_count);
    if (files.size() != expected) {
        throw ValueError("ImportTexture: " + std::to_string(files.size()) + " file(s) match '" +
                         path + "' but the model needs " + std::to_string(expected));
    }

    progress.update("read", 0.0);
    std::vector<Image> loaded;
    for (std::size_t i = 0; i < files.size(); ++i) {
        Image image = read_image(files[i]);
        if (image.empty() || image.width() > texturing::kPageSizeMax ||
            image.height() > texturing::kPageSizeMax) {
            throw ValueError("ImportTexture: '" + files[i] + "' has an unusable size");
        }
        loaded.push_back(std::move(image));
        progress.update("read", static_cast<double>(i + 1) / static_cast<double>(files.size()));
    }

    // Commit: every file decoded.
    std::vector<Image>& pages = chunk->model_textures();
    if (page >= 0) {
        if (pages.size() < static_cast<std::size_t>(page_count)) {
            pages.resize(static_cast<std::size_t>(page_count));
        }
        pages[static_cast<std::size_t>(page)] = std::move(loaded[0]);
    } else {
        pages = std::move(loaded);
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ImportTexture: " << files.size() << " page(s) imported";
    }
}

}  // namespace alphashape
