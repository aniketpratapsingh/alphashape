#include "common/io/project_io.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <sstream>
#include <string>
#include <utility>

#include "base/io/zip.hpp"
#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "base/io/lazy_source.hpp"
#include "common/core/lazy_asset.hpp"
#include "common/io/doc_xml.hpp"

namespace alphashape {

namespace fs = std::filesystem;

namespace {

/// The process-wide streaming threshold. A single product at or above this
/// encoded size is streamed through a scratch file on save and load. It is a
/// plain atomic so a test can lower it without threading a parameter through
/// every caller; the default keeps ordinary projects on the in-memory path.
std::atomic<std::uint64_t> g_stream_threshold{std::uint64_t(256) << 20};

/// Whether load() leaves heavy payloads in the archive; see ProjectIO::lazy_load.
std::atomic<bool> g_lazy_load{false};

constexpr const char* kManifestMagic = "alphashape-project";
constexpr const char* kFilesKey = "files=";
constexpr const char* kAbsolutePathsKey = "Project/AbsolutePaths";

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ProjectIOError("cannot open '" + path.string() + "'");
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

void write_file_atomically(const fs::path& path, const std::vector<std::uint8_t>& bytes) {
    fs::path tmp = path;
    tmp += ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            std::error_code ignored;
            fs::remove(tmp, ignored);
            throw ProjectIOError("cannot write '" + tmp.string() + "'");
        }
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!out) {
            std::error_code ignored;
            fs::remove(tmp, ignored);
            throw ProjectIOError("short write to '" + tmp.string() + "'");
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw ProjectIOError("cannot replace '" + path.string() + "': " + ec.message());
    }
}

/// Write the archive through a ZipStreamWriter into a temp file in the same
/// directory, then rename it over `path`. Same semantics as
/// write_file_atomically, but the entries are streamed to disk one at a time
/// instead of being built whole in memory.
void write_archive_atomically(const fs::path& path,
                              const std::function<void(ZipStreamWriter&)>& fill) {
    fs::path tmp = path;
    tmp += ".tmp";
    try {
        ZipStreamWriter writer(platform::path_to_utf8(tmp));
        fill(writer);
        writer.finish();
    } catch (...) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code ignored;
        fs::remove(tmp, ignored);
        throw ProjectIOError("cannot replace '" + path.string() + "': " + ec.message());
    }
}

/// "dir/name.psx" -> "dir/name". Only the extension of the final component is
/// stripped, so a dot in a directory name is left alone.
fs::path strip_extension(const fs::path& path) {
    fs::path out = path;
    out.replace_extension();
    return out;
}

/// An absolute UTF-8 form of `directory`, so a bare relative project path still
/// yields a stable base for stored frame paths.
std::string absolute_directory(const fs::path& directory) {
    std::error_code ec;
    fs::path absolute = fs::absolute(directory, ec);
    if (ec) {
        absolute = directory;
    }
    absolute = absolute.lexically_normal();
    absolute.make_preferred();
    return platform::path_to_utf8(absolute);
}

/// The directory frame paths are stored relative to: the project file's own
/// directory. A project.zip opened directly lives in `<base>.files`, so its
/// base is the grandparent.
std::string project_directory(const fs::path& project) {
    fs::path directory = project.parent_path();
    if (project.extension() == ".zip" && directory.extension() == ".files") {
        directory = directory.parent_path();
    }
    return absolute_directory(directory);
}

/// The archive a save to `project` writes: the project itself for the
/// single-file form, otherwise "<base>.files/project.zip".
fs::path archive_path_for(const fs::path& project) {
    if (project.extension() == ".psz") {
        return project;
    }
    return platform::path_from_utf8(platform::path_to_utf8(strip_extension(project)) +
                                    ".files") /
           "project.zip";
}

/// Point every payload a save carried over at the entry names the new archive
/// gave it, for the payloads that were read from the archive the save replaced.
void apply_rebinds(const LazyRebindLog& log, const fs::path& archive) {
    const std::string target = platform::path_to_utf8(archive);
    for (const LazyRebind& item : log.items) {
        if (item.asset->source() != nullptr && item.asset->source()->is_file(target)) {
            item.asset->records() = item.records;
        }
    }
}

/// True when `chunk` still has a payload in the archive `archive`.
bool has_payload_in(const Chunk& chunk, const std::string& archive) {
    const auto in_archive = [&archive](const std::shared_ptr<LazyAsset>& lazy) {
        return lazy != nullptr && !lazy->loaded() && lazy->source() != nullptr &&
               lazy->source()->is_file(archive);
    };
    if (chunk.tie_points_pending() && in_archive(chunk.tie_points_lazy())) {
        return true;
    }
    const auto any = [&in_archive](const auto& slots) {
        return std::any_of(slots.begin(), slots.end(),
                           [&in_archive](const auto& slot) { return in_archive(slot.lazy); });
    };
    return any(chunk.point_clouds_unloaded()) || any(chunk.models_unloaded()) ||
           any(chunk.depth_map_sets_unloaded()) || any(chunk.elevations_unloaded()) ||
           any(chunk.orthomosaics_unloaded()) || any(chunk.tiled_models_unloaded());
}

}  // namespace

void ProjectIO::save(const Document& document, const std::string& path,
                     bool absolute_paths) {
    const fs::path project = platform::path_from_utf8(path);
    const bool single_file = project.extension() == ".psz";
    const fs::path base = strip_extension(project);
    const fs::path files_dir =
        platform::path_from_utf8(platform::path_to_utf8(base) + ".files");
    const fs::path zip_path = files_dir / "project.zip";

    // The absolute/relative choice is recorded in doc.xml but is a property of
    // the container, not application metadata: it is written on this shallow
    // copy (the chunks are shared) and consumed on load.
    Document view = document;
    // Absence means relative, so the key is written only for the non-default
    // choice. This keeps the directory form byte-identical with a writer that
    // predates the key.
    if (absolute_paths) {
        view.meta().set(kAbsolutePathsKey, "true");
    }

    IoContext context;
    context.project_dir = project_directory(project);
    // Use the project cache only when it belongs to this document: a save-as to
    // a new path must not leave a cache directory behind that no Document will
    // ever clear. The codec then uses the platform temporary directory.
    const std::string cache_dir = project_cache_directory(path);
    if (cache_dir == document.cache_dir()) {
        context.scratch_dir = cache_dir;
    }
    context.absolute_paths = absolute_paths;
    context.stream_threshold = g_stream_threshold.load();
    // Payloads that were never decoded are copied from the archive they were
    // read from; the log lets them follow the file if this save replaces it.
    context.rebind_log = std::make_shared<LazyRebindLog>();

    if (single_file) {
        // One archive carrying exactly what project.zip carries: doc.xml plus
        // every chunk payload sidecar. Streamed entry by entry to the temp file.
        write_archive_atomically(project, [&](ZipStreamWriter& writer) {
            write_document(view, writer, Document::kFormatVersion, context);
        });
        apply_rebinds(*context.rebind_log, project);
        return;
    }

    // The directory is created before the archive is streamed, but a document
    // that fails validation must leave nothing behind: the old in-memory writer
    // validated before touching the filesystem. Remember whether we created the
    // directory so a failed save can remove it again.
    std::error_code ec;
    const bool files_dir_existed = fs::exists(files_dir, ec);
    ec.clear();
    fs::create_directories(files_dir, ec);
    if (ec) {
        throw ProjectIOError("cannot create '" + files_dir.string() + "': " + ec.message());
    }
    try {
        write_archive_atomically(zip_path, [&](ZipStreamWriter& writer) {
            write_document(view, writer, Document::kFormatVersion, context);
        });
    } catch (...) {
        if (!files_dir_existed) {
            std::error_code ignored;
            fs::remove_all(files_dir, ignored);
        }
        throw;
    }
    apply_rebinds(*context.rebind_log, zip_path);

    std::ostringstream manifest;
    manifest << kManifestMagic << ' ' << Document::kFormatVersion << '\n'
             << kFilesKey << files_dir.filename().string() << "/project.zip\n";
    const std::string text = manifest.str();
    write_file_atomically(project, std::vector<std::uint8_t>(text.begin(), text.end()));
}

void Document::save(const std::string& path,
                    const std::vector<std::int32_t>& chunk_ids,
                    bool absolute_paths) const {
    if (chunk_ids.empty()) {
        ProjectIO::save(*this, path, absolute_paths);
        return;
    }

    // A view holding only the selected chunks. The chunks are shared, not
    // copied: the writer is read-only, and a subset save may cover a chunk
    // with tens of megabytes of assets.
    Document subset;
    subset.set_path(path);
    subset.workspace().chunks().clear();
    subset.global_crs() = global_crs_;
    subset.meta() = meta_;
    // next_chunk_id is written verbatim, so an appended copy can never collide
    // with an id the source project already used (§4.8).
    subset.workspace().set_next_chunk_id(workspace().next_chunk_id());

    std::int32_t first_kept = -1;
    for (const std::int32_t id : chunk_ids) {
        const auto& all = workspace().chunks();
        const auto it = std::find_if(all.begin(), all.end(),
                                     [id](const std::shared_ptr<Chunk>& chunk) {
                                         return chunk->id() == id;
                                     });
        if (it == all.end()) {
            throw ValueError("save: no chunk with id " + std::to_string(id));
        }
        auto& kept = subset.workspace().chunks();
        if (std::find_if(kept.begin(), kept.end(),
                         [id](const std::shared_ptr<Chunk>& chunk) {
                             return chunk->id() == id;
                         }) != kept.end()) {
            throw ValueError("save: chunk " + std::to_string(id) + " is listed twice");
        }
        kept.push_back(*it);
        if (first_kept < 0) {
            first_kept = id;
        }
    }

    // The active chunk must be in the file; a subset that excludes it falls
    // back to the first kept chunk.
    const bool active_kept =
        active_chunk_id_ >= 0 &&
        std::any_of(subset.workspace().chunks().begin(),
                    subset.workspace().chunks().end(),
                    [this](const std::shared_ptr<Chunk>& chunk) {
                        return chunk->id() == active_chunk_id_;
                    });
    subset.set_active_chunk_id(active_kept ? active_chunk_id_ : first_kept);

    // Saving over the archive some dropped chunk's payloads still live in
    // would leave them with nothing to load from: decode them first.
    const std::string archive = platform::path_to_utf8(archive_path_for(platform::path_from_utf8(path)));
    for (const std::shared_ptr<Chunk>& chunk : workspace().chunks()) {
        const std::int32_t id = chunk->id();
        if (std::find(chunk_ids.begin(), chunk_ids.end(), id) != chunk_ids.end()) {
            continue;
        }
        // Depth-map tiles still in an archive are extracted to scratch files, which
        // survive the replacement (a no-op for a store that was never lazy).
        if (chunk->depth_map_store() != nullptr) {
            chunk->depth_map_store()->extract_all_lazy_tiles();
        }
        if (!has_payload_in(*chunk, archive)) {
            continue;
        }
        (void)chunk->tie_points();
        (void)chunk->point_clouds();
        (void)chunk->models();
        (void)chunk->depth_map_sets();
        (void)chunk->elevations();
        (void)chunk->orthomosaics();
        (void)chunk->tiled_models();
    }

    ProjectIO::save(subset, path, absolute_paths);
}

std::shared_ptr<Document> ProjectIO::load(const std::string& path, ReadReport* report) {
    const fs::path project = platform::path_from_utf8(path);
    fs::path zip_path;

    if (project.extension() == ".psz" || project.extension() == ".zip") {
        // .psz is the single-file project; a bare .zip is the old direct
        // project.zip form. Both are read lazily: only the central directory is
        // parsed up front, and each entry is inflated when the reader asks.
        zip_path = project;
    } else {
        const auto bytes = read_file(project);
        std::istringstream manifest(std::string(bytes.begin(), bytes.end()));
        std::string magic;
        int version = 0;
        manifest >> magic >> version;
        if (magic != kManifestMagic) {
            throw ProjectIOError("Invalid project file: '" + path + "'");
        }
        std::string line;
        while (std::getline(manifest, line)) {
            if (line.rfind(kFilesKey, 0) == 0) {
                zip_path = project.parent_path() / line.substr(std::string(kFilesKey).size());
            }
        }
        if (zip_path.empty()) {
            throw ProjectIOError("Invalid project file: no files= entry in '" + path + "'");
        }
    }

    IoContext context;
    context.project_dir = project_directory(project);
    context.scratch_dir = project_cache_directory(path);
    context.stream_threshold = g_stream_threshold.load();
    std::shared_ptr<Document> document;
    if (g_lazy_load.load() || platform::get_env("ALPHASHAPE_LAZY_LOAD") == "1") {
        // The archive stays reachable through the source, so the heavy payloads
        // can be decoded (or copied by a save) after this call returns.
        context.lazy_source = LazySource::open(platform::path_to_utf8(zip_path));
        context.lazy_source->with_reader([&](const ZipSource& reader) {
            document = read_document(reader, report, context);
        });
    } else {
        ZipFileReader reader(platform::path_to_utf8(zip_path));
        document = read_document(reader, report, context);
    }
    document->set_path(path);

    // The storage flag describes how the file was written. Consume it so a
    // load/save round trip does not accumulate container bookkeeping in the
    // document's own metadata.
    auto& items = document->meta().items;
    items.erase(std::remove_if(items.begin(), items.end(),
                               [](const std::pair<std::string, std::string>& item) {
                                   return item.first == kAbsolutePathsKey;
                               }),
                items.end());
    return document;
}

void ProjectIO::set_stream_threshold(std::uint64_t bytes) {
    g_stream_threshold.store(bytes);
}

std::uint64_t ProjectIO::stream_threshold() {
    return g_stream_threshold.load();
}

void ProjectIO::set_lazy_load(bool enabled) {
    g_lazy_load.store(enabled);
}

bool ProjectIO::lazy_load() {
    return g_lazy_load.load();
}

}  // namespace alphashape
