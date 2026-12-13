#include "common/algorithm/texture/export_texture.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/page_layout.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"

namespace alphashape {
namespace texturing {

namespace {

/// The band count a multispectral BuildTexture recorded, or 0 for an ordinary
/// texture. The task records its parameters into the chunk meta, so the band
/// list is the authoritative record of how the pages are grouped.
int recorded_band_count(const Chunk& chunk) {
    const std::string* bands = chunk.meta().find("BuildTexture/texture_bands");
    if (bands == nullptr || bands->empty()) {
        return 0;
    }
    const ParamValue parsed = parse_param_value(ParamType::StringList, *bands);
    const auto* list = std::get_if<std::vector<std::string>>(&parsed);
    return list == nullptr ? 0 : static_cast<int>(list->size());
}

}  // namespace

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

std::vector<std::pair<int, std::string>> multispectral_export_paths(
    const std::string& path, OutputFormat format, int page, int band_count, int page_count,
    bool save_udim) {
    if (path.empty()) {
        throw ValueError("path is required");
    }
    if (band_count < 1 || band_count > kMaxTextureBands) {
        throw ValueError("band_count must be between 1 and " +
                         std::to_string(kMaxTextureBands));
    }
    if (page_count < 1 || page_count > kMaxTexturePages) {
        throw ValueError("page_count must be between 1 and " +
                         std::to_string(kMaxTexturePages));
    }
    const int total = multispectral_page_total(band_count, page_count);
    if (page < -1 || page >= total) {
        throw ValueError("page " + std::to_string(page) + " is out of range (the model has " +
                         std::to_string(total) + " pages)");
    }
    // UDIM tiles run 1001..1100, so at most kMaxTexturePages pages can be named
    // that way. A multispectral layout multiplies the page count by the band
    // count, which can exceed the tile range; refuse rather than emit tile
    // numbers past 1100.
    if (save_udim && total > kMaxTexturePages) {
        throw ValueError("save_udim cannot name " + std::to_string(total) +
                         " multispectral pages: UDIM tiles cover at most " +
                         std::to_string(kMaxTexturePages) +
                         " pages; export without save_udim or use fewer bands/pages");
    }
    const std::string ext = output_format_extension(format);
    const std::filesystem::path fs_path(path);
    const std::string stem =
        fs_path.has_extension() ? path.substr(0, path.size() - fs_path.extension().string().size())
                                : path;

    std::vector<int> selected;
    for (int p = 0; p < total; ++p) {
        if (page < 0 || p == page) {
            selected.push_back(p);
        }
    }
    std::vector<std::pair<int, std::string>> out;
    for (int p : selected) {
        const BandPage split = multispectral_page_split(p, page_count);
        if (save_udim) {
            out.emplace_back(p, udim_name(stem, p, ext));
        } else if (selected.size() == 1) {
            out.emplace_back(p, fs_path.has_extension() ? path : path + "." + ext);
        } else {
            out.emplace_back(p, stem + "_b" + std::to_string(split.band) + "_" +
                                    std::to_string(split.page) + "." + ext);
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
    // Read the slot, not model_textures(): a disk-backed page is composed one at a
    // time below instead of all at once.
    const ModelAsset* slot = chunk->active_model_slot();
    const std::size_t page_total = slot == nullptr ? 0 : slot->textures.size();
    if (page_total == 0) {
        throw Error("No texture");
    }
    const auto page_is_stored = [slot](std::size_t page) {
        return page < slot->page_stores.size() && slot->page_stores[page] != nullptr;
    };
    // A multispectral model carries one page group per band; name its files per
    // band so a band's pages sort together. An ordinary model keeps the
    // historical naming exactly.
    const int band_count = texturing::recorded_band_count(*chunk);
    std::vector<std::pair<int, std::string>> files;
    if (band_count > 0 && page_total % static_cast<std::size_t>(band_count) == 0) {
        const int page_count = static_cast<int>(page_total) / band_count;
        files = texturing::multispectral_export_paths(
            path, format, static_cast<int>(params.get_int("page")), band_count, page_count,
            params.get_bool("save_udim"));
    } else {
        files = texturing::texture_export_paths(
            path, format, static_cast<int>(params.get_int("page")),
            static_cast<int>(page_total), params.get_bool("save_udim"));
    }
    for (const auto& entry : files) {
        const auto page = static_cast<std::size_t>(entry.first);
        if (!page_is_stored(page) && slot->textures[page].empty()) {
            throw Error("ExportTexture: page " + std::to_string(entry.first) + " is empty");
        }
    }

    progress.update("write", 0.0);
    std::size_t done = 0;
    for (const auto& entry : files) {
        const auto page = static_cast<std::size_t>(entry.first);
        if (page_is_stored(page)) {
            // One page composed at a time; it is released before the next.
            const Image composed = slot->texture_page(page);
            write_image_file(entry.second, composed, nullptr, format, options);
        } else {
            write_image_file(entry.second, slot->textures[page], nullptr, format, options);
        }
        ++done;
        progress.update("write", static_cast<double>(done) / static_cast<double>(files.size()));
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "ExportTexture: " << files.size() << " file(s) written";
    }
}

}  // namespace alphashape
