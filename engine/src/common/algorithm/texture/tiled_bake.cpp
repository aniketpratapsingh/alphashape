#include "common/algorithm/texture/tiled_bake.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <utility>

#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/texture/bake_internal.hpp"
#include "common/core/budget_tile_gate.hpp"

namespace alphashape::texturing {
namespace {

using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// -- face-view table ----------------------------------------------------------
//
// face_views.bin, little-endian as written by this process:
//
//   char     magic[8] = "ASFVTAB1"
//   uint64   face_count
//   uint64   visible_total
//   record   { int32 camera_id; float score; } x face_count
//   uint64   offsets[face_count + 1]   (into the visible list)
//   int32    visible_camera_ids[visible_total]
//
// `camera_id` is the TexView camera id of the face's best view (-1 for none);
// `score` is the number of views that see the face. The visible list is in the
// FaceViews preference order. Cameras are named by id, not by view index, so the
// file is meaningful on its own.

constexpr char kTableMagic[8] = {'A', 'S', 'F', 'V', 'T', 'A', 'B', '1'};
constexpr std::streamoff kHeaderBytes = 8 + 8 + 8;
constexpr std::streamoff kRecordBytes = 8;

struct TableRecord {
    std::int32_t camera_id = -1;
    float score = 0.0F;
};

void write_table(const std::filesystem::path& path, const std::vector<TexView>& views,
                 const FaceViews& face_views) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw ProjectIOError("tiled bake: cannot write " + path.string());
    }
    const std::uint64_t faces = face_views.best.size();
    std::uint64_t total = 0;
    for (const auto& list : face_views.visible) {
        total += list.size();
    }
    out.write(kTableMagic, sizeof(kTableMagic));
    out.write(reinterpret_cast<const char*>(&faces), sizeof(faces));
    out.write(reinterpret_cast<const char*>(&total), sizeof(total));
    const auto camera_of = [&](int view) -> std::int32_t {
        if (view < 0) {
            return -1;
        }
        const std::int32_t id = views[static_cast<std::size_t>(view)].camera_id;
        if (id < 0) {
            throw ValueError("tiled bake: a view that labels a face has no camera id");
        }
        return id;
    };
    for (std::size_t f = 0; f < faces; ++f) {
        TableRecord record;
        record.camera_id = camera_of(face_views.best[f]);
        record.score = static_cast<float>(face_views.visible[f].size());
        out.write(reinterpret_cast<const char*>(&record), sizeof(record));
    }
    std::uint64_t offset = 0;
    for (std::size_t f = 0; f < faces; ++f) {
        out.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
        offset += face_views.visible[f].size();
    }
    out.write(reinterpret_cast<const char*>(&offset), sizeof(offset));
    for (std::size_t f = 0; f < faces; ++f) {
        for (const int view : face_views.visible[f]) {
            const std::int32_t id = camera_of(view);
            out.write(reinterpret_cast<const char*>(&id), sizeof(id));
        }
    }
    out.flush();
    if (!out) {
        throw ProjectIOError("tiled bake: short write to " + path.string());
    }
}

/// Reads the table back, face by face.
class TableReader {
public:
    TableReader(const std::filesystem::path& path, const std::vector<TexView>& views)
        : in_(path, std::ios::binary) {
        if (!in_) {
            throw ProjectIOError("tiled bake: cannot read " + path.string());
        }
        char magic[8] = {};
        in_.read(magic, sizeof(magic));
        in_.read(reinterpret_cast<char*>(&faces_), sizeof(faces_));
        in_.read(reinterpret_cast<char*>(&total_), sizeof(total_));
        if (!in_ || std::memcmp(magic, kTableMagic, sizeof(magic)) != 0) {
            throw ProjectIOError("tiled bake: " + path.string() + " is not a face-view table");
        }
        for (std::size_t v = 0; v < views.size(); ++v) {
            if (views[v].camera_id < 0) {
                continue;
            }
            if (!view_of_camera_.emplace(views[v].camera_id, static_cast<int>(v)).second) {
                throw ValueError("tiled bake: two views share camera id " +
                                 std::to_string(views[v].camera_id));
            }
        }
        offsets_start_ = kHeaderBytes + static_cast<std::streamoff>(faces_) * kRecordBytes;
        ids_start_ = offsets_start_ + static_cast<std::streamoff>(faces_ + 1) * 8;
    }

    /// The sparse lookup for the ascending face ids in `faces`.
    detail::FaceViewLookup lookup(const std::vector<int>& faces) {
        std::vector<int> best(faces.size(), -1);
        std::vector<std::vector<int>> visible(faces.size());
        for (std::size_t k = 0; k < faces.size(); ++k) {
            const auto f = static_cast<std::uint64_t>(faces[k]);
            if (f >= faces_) {
                throw ProjectIOError("tiled bake: face outside the face-view table");
            }
            TableRecord record;
            in_.seekg(kHeaderBytes + static_cast<std::streamoff>(f) * kRecordBytes);
            in_.read(reinterpret_cast<char*>(&record), sizeof(record));
            std::uint64_t range[2] = {0, 0};
            in_.seekg(offsets_start_ + static_cast<std::streamoff>(f) * 8);
            in_.read(reinterpret_cast<char*>(range), sizeof(range));
            if (!in_ || range[1] < range[0] || range[1] > total_) {
                throw ProjectIOError("tiled bake: corrupt face-view table");
            }
            best[k] = view_for(record.camera_id);
            std::vector<std::int32_t> ids(static_cast<std::size_t>(range[1] - range[0]));
            if (!ids.empty()) {
                in_.seekg(ids_start_ + static_cast<std::streamoff>(range[0]) * 4);
                in_.read(reinterpret_cast<char*>(ids.data()),
                         static_cast<std::streamsize>(ids.size() * sizeof(std::int32_t)));
                if (!in_) {
                    throw ProjectIOError("tiled bake: corrupt face-view table");
                }
            }
            visible[k].reserve(ids.size());
            for (const std::int32_t id : ids) {
                visible[k].push_back(view_for(id));
            }
        }
        return detail::FaceViewLookup(faces, std::move(best), std::move(visible));
    }

private:
    int view_for(std::int32_t camera_id) const {
        if (camera_id < 0) {
            return -1;
        }
        const auto it = view_of_camera_.find(camera_id);
        if (it == view_of_camera_.end()) {
            throw ProjectIOError("tiled bake: the face-view table names an unknown camera");
        }
        return it->second;
    }

    std::ifstream in_;
    std::uint64_t faces_ = 0;
    std::uint64_t total_ = 0;
    std::streamoff offsets_start_ = 0;
    std::streamoff ids_start_ = 0;
    std::unordered_map<std::int32_t, int> view_of_camera_;
};

/// Tile index range [first, last] a texel range [lo, hi] reaches.
void tile_range(long lo, long hi, int size, int tile, int& first, int& last) {
    lo = std::clamp<long>(lo, 0, size - 1);
    hi = std::clamp<long>(hi, 0, size - 1);
    if (hi < lo) {
        hi = lo;
    }
    first = static_cast<int>(lo / tile);
    last = static_cast<int>(hi / tile);
}

}  // namespace

TileFaceLists build_tile_face_lists(const Mesh& mesh, int texture_size, int tile) {
    if (texture_size < 1 || tile < 1) {
        throw ValueError("build_tile_face_lists: texture_size and tile must be positive");
    }
    if (mesh.uv_faces.size() != mesh.faces.size()) {
        throw ValueError("build_tile_face_lists: uv_faces size does not match faces");
    }
    TileFaceLists lists;
    lists.texture_size = texture_size;
    lists.tile = tile;
    lists.cols = (texture_size + tile - 1) / tile;
    lists.rows = lists.cols;
    lists.faces.assign(static_cast<std::size_t>(lists.cols) * static_cast<std::size_t>(lists.rows),
                       {});
    const double s = static_cast<double>(texture_size);
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& tri = mesh.uv_faces[f];
        double lo_u = 0.0;
        double hi_u = 0.0;
        double lo_v = 0.0;
        double hi_v = 0.0;
        bool finite = true;
        for (int k = 0; k < 3; ++k) {
            const std::size_t idx = static_cast<std::size_t>(tri[k]);
            if (idx >= mesh.uvs.size()) {
                throw ValueError("build_tile_face_lists: uv index out of range");
            }
            const double u = static_cast<double>(mesh.uvs[idx].x());
            const double v = static_cast<double>(mesh.uvs[idx].y());
            finite = finite && std::isfinite(u) && std::isfinite(v);
            lo_u = k == 0 ? u : std::min(lo_u, u);
            hi_u = k == 0 ? u : std::max(hi_u, u);
            lo_v = k == 0 ? v : std::min(lo_v, v);
            hi_v = k == 0 ? v : std::max(hi_v, v);
        }
        int tx0 = 0;
        int tx1 = 0;
        int ty0 = 0;
        int ty1 = 0;
        if (finite) {
            // The bounding box the rasteriser scans (build_texel_map in bake.cpp).
            // Clamp in double first: a uv far outside the page must not overflow.
            const auto texel = [](double value) {
                return static_cast<long>(std::clamp(value, -1.0e9, 1.0e9));
            };
            tile_range(texel(std::floor(lo_u * s - 0.5)), texel(std::ceil(hi_u * s - 0.5)),
                       texture_size, tile, tx0, tx1);
            tile_range(texel(std::floor(lo_v * s - 0.5)), texel(std::ceil(hi_v * s - 0.5)),
                       texture_size, tile, ty0, ty1);
        }
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                lists.faces[static_cast<std::size_t>(ty) * static_cast<std::size_t>(lists.cols) +
                            static_cast<std::size_t>(tx)]
                    .push_back(static_cast<std::int32_t>(f));
            }
        }
    }
    return lists;
}

std::shared_ptr<TexturePageStore> bake_texture_tiled(const Mesh& mesh,
                                                     const std::vector<TexView>& views,
                                                     FaceViews& face_views, int texture_size,
                                                     const BakeOptions& options,
                                                     const TiledBakeOptions& tiled,
                                                     std::shared_ptr<ScratchDir> scratch,
                                                     const std::string& name) {
    if (tiled.bake_tile < 16 || tiled.bake_tile > 4096 || tiled.bake_tile % 16 != 0) {
        throw ValueError("bake_texture_tiled: bake_tile must be a multiple of 16 in [16, 4096]");
    }
    if (!scratch) {
        throw ValueError("bake_texture_tiled: a scratch directory is required");
    }
    const auto phase = [&](const char* label) {
        if (tiled.on_phase) {
            tiled.on_phase(label);
        }
    };
    TiledBakeStats stats;

    // -- gains, filters and the face-view table --------------------------------
    phase("table");
    const Clock::time_point table_start = Clock::now();
    detail::BakeEngine engine(mesh, views, face_views, texture_size, options);
    if (!engine.tileable()) {
        throw ValueError("bake_texture_tiled: natural blending needs the whole page");
    }
    const std::filesystem::path table_path = scratch->file(name + "/face_views.bin");
    write_table(table_path, views, face_views);
    scratch->note_bytes(std::filesystem::file_size(table_path));
    face_views = FaceViews{};  // the table replaces it
    const TileFaceLists lists = build_tile_face_lists(mesh, texture_size, tiled.bake_tile);
    for (const auto& list : lists.faces) {
        stats.faces_binned += list.size();
    }
    TableReader table(table_path, views);
    stats.table_seconds = seconds_since(table_start);
    platform::release_free_memory();

    // -- the tiles ---------------------------------------------------------------
    phase("bake");
    const Clock::time_point bake_start = Clock::now();
    std::shared_ptr<TexturePageStore> page = TexturePageStore::create(
        scratch, name, texture_size, texture_size, 3, tiled.bake_tile);
    core::MemoryBudget& budget =
        tiled.budget != nullptr ? *tiled.budget : core::active_budget();
    stats.halo = detail::tile_halo(options, detail::kTileFillPasses);
    stats.tiles = lists.cols * lists.rows;
    const int tile = tiled.bake_tile;
    for (int ty = 0; ty < lists.rows; ++ty) {
        for (int tx = 0; tx < lists.cols; ++tx) {
            if (tiled.cancelled && tiled.cancelled()) {
                throw CancelledError("tiled bake cancelled");
            }
            detail::TexelWindow core_rect;
            core_rect.size = texture_size;
            core_rect.x0 = tx * tile;
            core_rect.y0 = ty * tile;
            core_rect.w = page->tile_width(tx);
            core_rect.h = page->tile_height(ty);

            // A hole deeper than the fill passes the window allows leaves chart
            // texels uncoloured. Repeat the tile with twice the passes until none
            // is left, the extra passes stop helping, or the cap is reached.
            std::vector<std::uint8_t> rgb;
            std::size_t previous_unresolved = static_cast<std::size_t>(-1);
            for (int passes = detail::kTileFillPasses;; passes *= 2) {
                const int halo = detail::tile_halo(options, passes);

                // Faces of every tile the haloed rectangle touches, ascending.
                const int fx0 = std::max(core_rect.x0 - halo, 0) / tile;
                const int fx1 = (std::min(core_rect.x0 + core_rect.w + halo, texture_size) - 1) / tile;
                const int fy0 = std::max(core_rect.y0 - halo, 0) / tile;
                const int fy1 = (std::min(core_rect.y0 + core_rect.h + halo, texture_size) - 1) / tile;
                std::vector<int> faces;
                for (int y = fy0; y <= fy1; ++y) {
                    for (int x = fx0; x <= fx1; ++x) {
                        const auto& list = lists.at(x, y);
                        faces.insert(faces.end(), list.begin(), list.end());
                    }
                }
                std::sort(faces.begin(), faces.end());
                faces.erase(std::unique(faces.begin(), faces.end()), faces.end());

                const std::size_t window_w = static_cast<std::size_t>(
                    std::min(core_rect.x0 + core_rect.w + halo, texture_size) -
                    std::max(core_rect.x0 - halo, 0));
                const std::size_t window_h = static_cast<std::size_t>(
                    std::min(core_rect.y0 + core_rect.h + halo, texture_size) -
                    std::max(core_rect.y0 - halo, 0));
                const std::uint64_t window_bytes =
                    detail::BakeEngine::window_bytes(window_w * window_h, options) +
                    faces.size() * (sizeof(int) + 64);
                stats.peak_window_bytes = std::max(stats.peak_window_bytes, window_bytes);
                core::BudgetPermit permit = budget.reserve(window_bytes);

                const detail::FaceViewLookup lookup = table.lookup(faces);
                const std::size_t unresolved =
                    engine.bake_rect(core_rect, passes, faces, lookup, rgb);
                if (unresolved == 0 || unresolved >= previous_unresolved ||
                    passes * 2 > detail::kMaxTileFillPasses) {
                    break;
                }
                previous_unresolved = unresolved;
                ++stats.retried_tiles;
            }
            page->write_tile(tx, ty, rgb.data());
            if (tiled.on_progress) {
                tiled.on_progress(static_cast<double>(ty * lists.cols + tx + 1) /
                                  static_cast<double>(lists.cols * lists.rows));
            }
        }
    }
    phase("flush");
    page->flush();
    platform::release_free_memory();
    stats.bake_seconds = seconds_since(bake_start);
    if (tiled.stats != nullptr) {
        *tiled.stats = stats;
    }
    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "tiled bake: " << texture_size << "x" << texture_size << " page in "
                            << stats.tiles << " tile(s) of " << tile << ", halo " << stats.halo
                            << ", table " << stats.table_seconds << " s, bake "
                            << stats.bake_seconds << " s";
    }
    return page;
}

}  // namespace alphashape::texturing
