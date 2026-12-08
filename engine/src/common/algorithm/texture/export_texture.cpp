#include "common/algorithm/texture/export_texture.hpp"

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

namespace alphashape {
namespace texturing {

std::vector<std::pair<int, std::string>> texture_export_paths(const std::string& path,
                                                              OutputFormat format, int page,
                                                              int page_count, bool save_udim) {
    if (path.empty()) {
        throw ValueError("path is required");
    }
    if (page < -1 || page >= page_count) {
        throw ValueError("page " + std::to_string(page) + " is out of range (the model has " +
                         std::to_string(page_count) + " pages)");
    }
    const std::string ext = output_format_extension(format);
    const std::filesystem::path fs_path(path);
    const std::string stem =
        fs_path.has_extension() ? path.substr(0, path.size() - fs_path.extension().string().size())
                                : path;

    std::vector<int> selected;
    for (int p = 0; p < page_count; ++p) {
        if (page < 0 || p == page) {
            selected.push_back(p);
        }
    }
    std::vector<std::pair<int, std::string>> out;
    for (int p : selected) {
        if (save_udim) {
            out.emplace_back(p, udim_name(stem, p, ext));
        } else if (selected.size() == 1) {
            out.emplace_back(p, fs_path.has_extension() ? path : path + "." + ext);
        } else {
            out.emplace_back(p, stem + "_" + std::to_string(p) + "." + ext);
        }
    }
    return out;
}

}  // namespace texturing

void ExportTextureTask::declare_params(Params& params) const {
    params.declare({"path", ParamType::String, std::string{},
                    "Destination file path. Several pages are written as <stem>_<page>.<ext>, or "
                    "as <stem>.<tile>.<ext> with save_udim."});
    params.declare({"format", ParamType::String, std::string{},
                    "Image format: png, jpg, tif, tga or bmp. Empty takes the path's extension, "
                    "else png. exr is not available in this build."});
    params.declare({"page", ParamType::Int, std::int64_t{-1}, "Page to export, or -1 for every page."});
    params.declare({"save_udim", ParamType::Bool, false,
                    "Name the files with UDIM tile numbers (1001 for page 0)."});
    params.declare({"quality", ParamType::Int, std::int64_t{90}, "JPEG quality, 1 to 100."});
}

std::vector<Stage> ExportTextureTask::stages() const {
    return {Stage{"write", 0}};
}

void ExportTextureTask::apply(Document& document, Params& params, const Progress& progress) {
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("path is required");
    }
    std::string format_text = params.get_string("format");
    if (format_text.empty()) {
        const std::filesystem::path p(path);
        format_text = p.has_extension() ? p.extension().string().substr(1) : std::string("png");
    }
    OutputFormat format = OutputFormat::Png;
    if (!parse_output_format(format_text, format)) {
        throw ValueError(output_format_error(format_text));
    }
    const std::int64_t quality = params.get_int("quality");
    if (quality < 1 || quality > 100) {
        throw ValueError("quality must be within [1, 100]");
    }
    WriteOptions options;
    options.jpeg_quality = static_cast<int>(quality);

    const Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("ExportTexture needs an active chunk");
    }
    const std::vector<Image>& pages = chunk->model_textures();
    if (pages.empty()) {
        throw Error("No texture");
    }
    const auto files = texturing::texture_export_paths(
        path, format, static_cast<int>(params.get_int("page")), static_cast<int>(pages.size()),
        params.get_bool("save_udim"));
    for (const auto& entry : files) {
        if (pages[static_cast<std::size_t>(entry.first)].empty()) {
            throw Error("ExportTexture: page " + std::to_string(entry.first) + " is empty");
        }
    }

    progress.update("write", 0.0);
    std::size_t done = 0;
    for (const auto& entry : files) {
        write_image_file(entry.second, pages[static_cast<std::size_t>(entry.first)], nullptr, format,
                         options);
        ++done;
        progress.update("write", static_cast<double>(done) / static_cast<double>(files.size()));
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportTexture: " << files.size() << " file(s) written";
    }
}

}  // namespace alphashape
