#include "common/algorithm/mesh/out_of_core_mesher.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

#include "base/algorithm/voxel_grid.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "model/mesh/decimate.hpp"
#include "model/mesh/marching_tetrahedra.hpp"
#include "model/mesh/mesh_ops.hpp"

namespace alphashape::meshing {
namespace {

/// Marks a voxel whose initial value is still to be propagated. A quiet NaN
/// bit pattern: a measured voxel's weighted median is always finite.
constexpr std::uint32_t kUnassigned = 0x7FC00000U;

std::size_t sz(int v) { return static_cast<std::size_t>(v); }

float word_to_float(std::uint32_t w) {
    float f = 0.0F;
    std::memcpy(&f, &w, 4);
    return f;
}

std::uint32_t float_to_word(float f) {
    std::uint32_t w = 0;
    std::memcpy(&w, &f, 4);
    return w;
}

bool has_solver_state(const OutOfCoreVolume& volume) {
    return volume.spec().layout == BrickLayout::HistogramTv ||
           volume.spec().layout == BrickLayout::HistogramTgv;
}

// -- initial field -----------------------------------------------------------

/// One breadth-first pass over every active brick. Returns whether any voxel
/// was assigned.
bool fill_pass(OutOfCoreVolume& volume, int level, const GridSpec& grid) {
    const int edge = volume.brick_edge();
    bool changed = false;
    volume.foreach_brick(level, [&](const BlockInfo& b) {
        const int rx0 = std::max(0, b.x0 - 1);
        const int ry0 = std::max(0, b.y0 - 1);
        const int rz0 = std::max(0, b.z0 - 1);
        const int rx1 = std::min(grid.nx, b.x0 + b.nx + 1);
        const int ry1 = std::min(grid.ny, b.y0 + b.ny + 1);
        const int rz1 = std::min(grid.nz, b.z0 + b.nz + 1);
        const int rnx = rx1 - rx0;
        const int rny = ry1 - ry0;
        const int rnz = rz1 - rz0;
        std::vector<std::uint32_t> w = volume.read_words(level, rx0, ry0, rz0, rnx, rny, rnz,
                                                         kHistogramChannels, 2);

        // Activity of the 27 bricks around this one, for the halo voxels.
        bool active[3][3][3];
        for (int dz = 0; dz < 3; ++dz) {
            for (int dy = 0; dy < 3; ++dy) {
                for (int dx = 0; dx < 3; ++dx) {
                    const VolumeDims bc = volume.brick_count(level);
                    const int ax = b.bx + dx - 1;
                    const int ay = b.by + dy - 1;
                    const int az = b.bz + dz - 1;
                    active[dz][dy][dx] = ax >= 0 && ay >= 0 && az >= 0 && ax < bc.x &&
                                         ay < bc.y && az < bc.z &&
                                         volume.brick_active(level, ax, ay, az);
                }
            }
        }
        const auto in_brick = [&](int x, int y, int z) {
            return x >= b.x0 && x < b.x0 + b.nx && y >= b.y0 && y < b.y0 + b.ny &&
                   z >= b.z0 && z < b.z0 + b.nz;
        };
        const auto offset = [&](int v, int origin) {
            return v < origin ? 0 : (v >= origin + edge ? 2 : 1);
        };
        const auto at = [&](int x, int y, int z) {
            return (sz(z - rz0) * sz(rny) + sz(y - ry0)) * sz(rnx) + sz(x - rx0);
        };

        // Halo voxels of an inactive brick carry no state: they must not seed.
        std::vector<std::uint32_t> queue;
        queue.reserve(w.size() / 2);
        for (int z = rz0; z < rz1; ++z) {
            for (int y = ry0; y < ry1; ++y) {
                for (int x = rx0; x < rx1; ++x) {
                    const std::size_t i = at(x, y, z);
                    if (!in_brick(x, y, z) &&
                        !active[offset(z, b.z0)][offset(y, b.y0)][offset(x, b.x0)]) {
                        w[2 * i] = kUnassigned;
                        w[2 * i + 1] = kUnassigned;
                        continue;
                    }
                    if (w[2 * i] != kUnassigned) {
                        queue.push_back(static_cast<std::uint32_t>(i));
                    }
                }
            }
        }

        std::size_t assigned = 0;
        std::size_t head = 0;
        const std::size_t stride_y = sz(rnx);
        const std::size_t stride_z = stride_y * sz(rny);
        while (head < queue.size()) {
            const std::size_t i = queue[head++];
            const int x = rx0 + static_cast<int>(i % stride_y);
            const int y = ry0 + static_cast<int>((i / stride_y) % sz(rny));
            const int z = rz0 + static_cast<int>(i / stride_z);
            const int neighbours[6][3] = {{x - 1, y, z}, {x + 1, y, z}, {x, y - 1, z},
                                          {x, y + 1, z}, {x, y, z - 1}, {x, y, z + 1}};
            for (const auto& n : neighbours) {
                if (n[0] < rx0 || n[0] >= rx1 || n[1] < ry0 || n[1] >= ry1 || n[2] < rz0 ||
                    n[2] >= rz1 || !in_brick(n[0], n[1], n[2])) {
                    continue;
                }
                const std::size_t j = at(n[0], n[1], n[2]);
                if (w[2 * j] != kUnassigned) {
                    continue;
                }
                w[2 * j] = w[2 * i];
                w[2 * j + 1] = w[2 * i];
                queue.push_back(static_cast<std::uint32_t>(j));
                ++assigned;
            }
        }
        if (assigned == 0) {
            return;
        }
        changed = true;
        std::vector<std::uint32_t> block(sz(b.nx) * sz(b.ny) * sz(b.nz) * 2U);
        for (int z = 0; z < b.nz; ++z) {
            for (int y = 0; y < b.ny; ++y) {
                for (int x = 0; x < b.nx; ++x) {
                    const std::size_t from = at(b.x0 + x, b.y0 + y, b.z0 + z);
                    const std::size_t to = (sz(z) * sz(b.ny) + sz(y)) * sz(b.nx) + sz(x);
                    block[2 * to] = w[2 * from];
                    block[2 * to + 1] = w[2 * from + 1];
                }
            }
        }
        volume.write_words(level, b.x0, b.y0, b.z0, b.nx, b.ny, b.nz, kHistogramChannels, 2,
                           block);
    });
    return changed;
}

// -- extraction --------------------------------------------------------------

/// A growing array stored in fixed-size chunks, so appending never copies the
/// existing elements.
template <typename T>
class ChunkedArray {
public:
    static constexpr std::size_t kChunk = std::size_t{1} << 18;

    void push_back(const T& value) {
        if (chunks_.empty() || chunks_.back().size() == kChunk) {
            chunks_.emplace_back();
            chunks_.back().reserve(kChunk);
        }
        chunks_.back().push_back(value);
        ++size_;
    }
    std::size_t size() const { return size_; }
    const T& operator[](std::size_t i) const { return chunks_[i / kChunk][i % kChunk]; }

    /// Move everything into one vector, releasing each chunk as it is copied.
    std::vector<T> take() {
        std::vector<T> out;
        out.reserve(size_);
        for (std::vector<T>& chunk : chunks_) {
            out.insert(out.end(), chunk.begin(), chunk.end());
            std::vector<T>().swap(chunk);
        }
        chunks_.clear();
        size_ = 0;
        return out;
    }

private:
    std::vector<std::vector<T>> chunks_;
    std::size_t size_ = 0;
};

struct EdgeKey {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;
    bool operator==(const EdgeKey& other) const { return lo == other.lo && hi == other.hi; }
};

struct EdgeKeyHash {
    std::size_t operator()(const EdgeKey& k) const {
        std::uint64_t h = k.lo * 0x9E3779B97F4A7C15ULL;
        h ^= (k.hi + 0x7F4A7C15ULL + (h << 6U) + (h >> 2U)) * 0xC2B2AE3D27D4EB4FULL;
        return static_cast<std::size_t>(h ^ (h >> 29U));
    }
};

/// The brick-local corner block and its masks for one brick.
struct BrickBlock {
    int cx = 0;  ///< cubes along x owned by the brick
    int cy = 0;
    int cz = 0;
};

/// 6-neighbourhood dilation of `mask` over a box, `steps` times.
void dilate_box(std::vector<std::uint8_t>& mask, int nx, int ny, int nz, int steps) {
    std::vector<std::uint8_t> next = mask;
    const std::size_t stride_y = sz(nx);
    const std::size_t stride_z = stride_y * sz(ny);
    for (int s = 0; s < steps; ++s) {
        for (int z = 0; z < nz; ++z) {
            for (int y = 0; y < ny; ++y) {
                for (int x = 0; x < nx; ++x) {
                    const std::size_t i = sz(z) * stride_z + sz(y) * stride_y + sz(x);
                    if (mask[i] != 0U) {
                        next[i] = 1U;
                        continue;
                    }
                    const bool touches = (x > 0 && mask[i - 1U] != 0U) ||
                                         (x + 1 < nx && mask[i + 1U] != 0U) ||
                                         (y > 0 && mask[i - stride_y] != 0U) ||
                                         (y + 1 < ny && mask[i + stride_y] != 0U) ||
                                         (z > 0 && mask[i - stride_z] != 0U) ||
                                         (z + 1 < nz && mask[i + stride_z] != 0U);
                    next[i] = touches ? 1U : 0U;
                }
            }
        }
        mask.swap(next);
    }
}

}  // namespace

void fill_unmeasured_field(OutOfCoreVolume& volume, int level, const Progress& progress) {
    if (!has_solver_state(volume)) {
        throw ValueError("fill_unmeasured_field: the volume holds no solver state");
    }
    const GridSpec grid = volume.grid(level);
    bool changed = true;
    int passes = 0;
    while (changed) {
        if (progress.is_cancelled()) {
            throw CancelledError("fill_unmeasured_field: cancelled");
        }
        changed = fill_pass(volume, level, grid);
        ++passes;
        progress.update("initialise", std::min(0.9, 0.1 * passes));
    }
    // Bricks no measurement reached: free space.
    const std::uint32_t free_space = float_to_word(1.0F);
    volume.foreach_brick(level, [&](const BlockInfo& b) {
        std::vector<std::uint32_t> w = volume.read_words(level, b.x0, b.y0, b.z0, b.nx, b.ny,
                                                         b.nz, kHistogramChannels, 2);
        bool any = false;
        for (std::size_t i = 0; i < w.size(); i += 2) {
            if (w[i] == kUnassigned) {
                w[i] = free_space;
                w[i + 1] = free_space;
                any = true;
            }
        }
        if (any) {
            volume.write_words(level, b.x0, b.y0, b.z0, b.nx, b.ny, b.nz, kHistogramChannels, 2,
                               w);
        }
    });
    progress.update("initialise", 1.0);
}

OocSurface extract_out_of_core_surface(const OutOfCoreVolume& volume, int level,
                                       const OocMeshOptions& options, const Progress& progress) {
    if (!has_solver_state(volume)) {
        throw ValueError("extract_out_of_core_surface: the volume holds no solver state");
    }
    if (options.mask_radius < -1) {
        throw ValueError("extract_out_of_core_surface: mask_radius must be at least -1");
    }
    const GridSpec grid = volume.grid(level);
    const float iso = volume.spec().iso;
    const int edge = volume.brick_edge();
    const std::uint64_t lattice_x = static_cast<std::uint64_t>(grid.nx);
    const std::uint64_t lattice_xy = lattice_x * static_cast<std::uint64_t>(grid.ny);
    const std::size_t brick_total = volume.active_brick_count(level);

    // Reserve the per-brick working buffers against the budget.
    const std::uint64_t block_voxels = static_cast<std::uint64_t>(edge + 1 + 2 * std::max(0, options.mask_radius));
    core::BudgetPermit permit = volume.memory_budget().reserve(
        block_voxels * block_voxels * block_voxels * 48ULL, progress, std::chrono::seconds(30));

    ChunkedArray<Eigen::Vector3d> vertices;
    ChunkedArray<Eigen::Vector3i> faces;
    std::unordered_map<EdgeKey, std::uint32_t, EdgeKeyHash> boundary_vertices;
    std::unordered_map<std::uint64_t, std::uint32_t> corner_vertices;
    OocSurface surface;
    OocMeshStats& stats = surface.stats;
    std::vector<IsoEdge> edges;

    const auto global_index = [&](std::uint64_t x, std::uint64_t y, std::uint64_t z) {
        return z * lattice_xy + y * lattice_x + x;
    };

    volume.foreach_brick(level, [&](const BlockInfo& b) {
        if (progress.is_cancelled()) {
            throw CancelledError("extract_out_of_core_surface: cancelled");
        }
        ++stats.bricks;
        const auto finish_brick = [&]() { surface.brick_face_end.push_back(faces.size()); };
        BrickBlock cubes;
        cubes.cx = std::min(b.nx, grid.nx - 1 - b.x0);
        cubes.cy = std::min(b.ny, grid.ny - 1 - b.y0);
        cubes.cz = std::min(b.nz, grid.nz - 1 - b.z0);
        if (cubes.cx <= 0 || cubes.cy <= 0 || cubes.cz <= 0) {
            finish_brick();
            return;
        }
        const int bx = cubes.cx + 1;
        const int by = cubes.cy + 1;
        const int bz = cubes.cz + 1;

        // Corner values; a corner in an inactive brick is outside.
        const std::vector<std::uint32_t> words = volume.read_words(
            level, b.x0, b.y0, b.z0, bx, by, bz, kHistogramChannels, 1);
        bool active[2][2][2];
        for (int dz = 0; dz < 2; ++dz) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const VolumeDims bc = volume.brick_count(level);
                    const int ax = b.bx + dx;
                    const int ay = b.by + dy;
                    const int az = b.bz + dz;
                    active[dz][dy][dx] = ax < bc.x && ay < bc.y && az < bc.z &&
                                         volume.brick_active(level, ax, ay, az);
                }
            }
        }
        VoxelGrid<float> field;
        field.spec.origin = Eigen::Vector3d(static_cast<double>(b.x0), static_cast<double>(b.y0),
                                            static_cast<double>(b.z0));
        field.spec.voxel = 1.0;
        field.spec.nx = bx;
        field.spec.ny = by;
        field.spec.nz = bz;
        field.data.resize(field.spec.size());
        std::vector<std::uint8_t> mask;
        if (options.mask_radius < 0) {
            mask.assign(field.data.size(), 1U);
        }
        bool below = false;
        bool above = false;
        for (int z = 0; z < bz; ++z) {
            for (int y = 0; y < by; ++y) {
                for (int x = 0; x < bx; ++x) {
                    const std::size_t i = field.spec.index(x, y, z);
                    const bool live = active[(b.z0 + z) / edge - b.bz][(b.y0 + y) / edge - b.by]
                                            [(b.x0 + x) / edge - b.bx];
                    const float u = live ? word_to_float(words[i]) : iso + 1.0F;
                    field.data[i] = u;
                    if (!live && !mask.empty()) {
                        mask[i] = 0U;  // no surface across an inactive brick
                    }
                    if (u < iso) {
                        below = true;
                    } else {
                        above = true;
                    }
                }
            }
        }
        if (!below || !above) {
            finish_brick();
            return;
        }

        // Observed mask of the corner block.
        if (options.mask_radius >= 0) {
            const int r = options.mask_radius;
            const int rx0 = std::max(0, b.x0 - r);
            const int ry0 = std::max(0, b.y0 - r);
            const int rz0 = std::max(0, b.z0 - r);
            const int rx1 = std::min(grid.nx, b.x0 + bx + r);
            const int ry1 = std::min(grid.ny, b.y0 + by + r);
            const int rz1 = std::min(grid.nz, b.z0 + bz + r);
            const int rnx = rx1 - rx0;
            const int rny = ry1 - ry0;
            const int rnz = rz1 - rz0;
            const std::vector<std::uint32_t> counts = volume.read_words(
                level, rx0, ry0, rz0, rnx, rny, rnz, 0, kHistogramBins);
            std::vector<std::uint8_t> measured(sz(rnx) * sz(rny) * sz(rnz), 0U);
            bool any = false;
            for (std::size_t v = 0; v < measured.size(); ++v) {
                for (int k = 0; k < kHistogramBins; ++k) {
                    if (counts[v * sz(kHistogramBins) + sz(k)] != 0U) {
                        measured[v] = 1U;
                        any = true;
                        break;
                    }
                }
            }
            if (!any) {
                finish_brick();
                return;
            }
            dilate_box(measured, rnx, rny, rnz, r);
            mask.assign(field.data.size(), 0U);
            for (int z = 0; z < bz; ++z) {
                for (int y = 0; y < by; ++y) {
                    for (int x = 0; x < bx; ++x) {
                        const std::size_t from = (sz(b.z0 + z - rz0) * sz(rny) +
                                                  sz(b.y0 + y - ry0)) * sz(rnx) +
                                                 sz(b.x0 + x - rx0);
                        mask[field.spec.index(x, y, z)] = measured[from];
                    }
                }
            }
        }

        const Mesh block = extract_isosurface_with_edges(
            field, iso, &mask, edges);
        if (block.faces.empty()) {
            finish_brick();
            return;
        }
        ++stats.bricks_with_surface;

        // Resolve every block vertex to a global id.
        std::vector<std::uint32_t> remap(block.vertices.size());
        const std::uint64_t strip = static_cast<std::uint64_t>(bx);
        const std::uint64_t plane = strip * static_cast<std::uint64_t>(by);
        const auto local_corner = [&](std::uint64_t index, int c[3]) {
            c[2] = static_cast<int>(index / plane);
            c[1] = static_cast<int>((index / strip) % static_cast<std::uint64_t>(by));
            c[0] = static_cast<int>(index % strip);
        };
        for (std::size_t v = 0; v < block.vertices.size(); ++v) {
            const Eigen::Vector3d& p = block.vertices[v];
            // A vertex exactly on a lattice corner has half-integer coordinates.
            bool on_corner = true;
            std::uint64_t corner[3] = {0, 0, 0};
            for (int a = 0; a < 3; ++a) {
                const double shifted = p[a] - 0.5;
                if (shifted != std::floor(shifted)) {
                    on_corner = false;
                    break;
                }
                corner[a] = static_cast<std::uint64_t>(shifted);
            }
            std::uint32_t id = 0;
            bool found = false;
            if (on_corner) {
                const std::uint64_t key = global_index(corner[0], corner[1], corner[2]);
                const auto it = corner_vertices.find(key);
                if (it != corner_vertices.end()) {
                    id = it->second;
                    found = true;
                    ++stats.shared_vertices;
                } else {
                    id = static_cast<std::uint32_t>(vertices.size());
                    corner_vertices.emplace(key, id);
                }
            } else {
                // Shared with another brick unless every cube around the edge is
                // owned by this brick.
                int c0[3];
                int c1[3];
                local_corner(edges[v].lo, c0);
                local_corner(edges[v].hi, c1);
                const int owned[3] = {cubes.cx, cubes.cy, cubes.cz};
                bool exclusive = true;
                for (int a = 0; a < 3; ++a) {
                    if (std::max(c0[a], c1[a]) < 1 || std::min(c0[a], c1[a]) > owned[a] - 1) {
                        exclusive = false;
                    }
                }
                if (exclusive) {
                    id = static_cast<std::uint32_t>(vertices.size());
                } else {
                    EdgeKey key;
                    key.lo = global_index(static_cast<std::uint64_t>(b.x0 + c0[0]),
                                          static_cast<std::uint64_t>(b.y0 + c0[1]),
                                          static_cast<std::uint64_t>(b.z0 + c0[2]));
                    key.hi = global_index(static_cast<std::uint64_t>(b.x0 + c1[0]),
                                          static_cast<std::uint64_t>(b.y0 + c1[1]),
                                          static_cast<std::uint64_t>(b.z0 + c1[2]));
                    if (key.hi < key.lo) {
                        std::swap(key.lo, key.hi);
                    }
                    const auto it = boundary_vertices.find(key);
                    if (it != boundary_vertices.end()) {
                        id = it->second;
                        found = true;
                        ++stats.shared_vertices;
                    } else {
                        id = static_cast<std::uint32_t>(vertices.size());
                        boundary_vertices.emplace(key, id);
                    }
                }
            }
            if (!found) {
                if (vertices.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
                    throw ValueError("extract_out_of_core_surface: more than 2^31 vertices");
                }
                vertices.push_back(grid.origin + grid.voxel * p);
            }
            remap[v] = id;
        }
        for (const Eigen::Vector3i& f : block.faces) {
            const std::uint32_t a = remap[sz(f[0])];
            const std::uint32_t c = remap[sz(f[1])];
            const std::uint32_t d = remap[sz(f[2])];
            if (a == c || c == d || a == d) {
                continue;  // two corners merged into one vertex
            }
            faces.push_back(Eigen::Vector3i(static_cast<int>(a), static_cast<int>(c),
                                            static_cast<int>(d)));
        }
        finish_brick();
        progress.update("extract_surface", static_cast<double>(stats.bricks) /
                                               static_cast<double>(std::max<std::size_t>(1, brick_total)));
    });

    stats.vertices = vertices.size();
    stats.faces = faces.size();
    surface.mesh.vertices = vertices.take();
    surface.mesh.faces = faces.take();
    return surface;
}

// -- decimation --------------------------------------------------------------

namespace {

struct PositionKey {
    std::uint64_t bits[3] = {0, 0, 0};
    explicit PositionKey(const Eigen::Vector3d& p) {
        for (int a = 0; a < 3; ++a) {
            const double v = p[a] == 0.0 ? 0.0 : p[a];
            std::memcpy(&bits[a], &v, 8);
        }
    }
    bool operator==(const PositionKey& o) const {
        return bits[0] == o.bits[0] && bits[1] == o.bits[1] && bits[2] == o.bits[2];
    }
};

struct PositionKeyHash {
    std::size_t operator()(const PositionKey& k) const {
        std::uint64_t h = 1469598103934665603ULL;
        for (const std::uint64_t b : k.bits) {
            h = (h ^ b) * 1099511628211ULL;
        }
        return static_cast<std::size_t>(h);
    }
};

constexpr std::uint32_t kNoBrick = 0xFFFFFFFFU;

/// Decimate each brick's faces as its own mesh with the vertices shared between
/// bricks pinned; reassemble into one mesh.
Mesh decimate_per_brick(OocSurface& surface, std::size_t target, bool preserve_boundary) {
    Mesh& mesh = surface.mesh;
    const std::size_t vertex_total = mesh.vertices.size();
    const std::size_t face_total = mesh.faces.size();
    const std::vector<std::size_t>& ends = surface.brick_face_end;

    // A vertex is shared when faces of two different bricks use it.
    std::vector<std::uint32_t> owner(vertex_total, kNoBrick);
    std::vector<std::uint8_t> shared(vertex_total, 0U);
    std::size_t begin = 0;
    for (std::size_t brick = 0; brick < ends.size(); ++brick) {
        for (std::size_t f = begin; f < ends[brick]; ++f) {
            for (int k = 0; k < 3; ++k) {
                const std::size_t v = static_cast<std::size_t>(mesh.faces[f][k]);
                if (owner[v] == kNoBrick) {
                    owner[v] = static_cast<std::uint32_t>(brick);
                } else if (owner[v] != static_cast<std::uint32_t>(brick)) {
                    shared[v] = 1U;
                }
            }
        }
        begin = ends[brick];
    }

    ChunkedArray<Eigen::Vector3d> out_vertices;
    ChunkedArray<Eigen::Vector3i> out_faces;
    std::unordered_map<std::uint32_t, std::uint32_t> shared_new;
    std::vector<int> local_of(vertex_total, -1);

    begin = 0;
    for (std::size_t brick = 0; brick < ends.size(); ++brick) {
        const std::size_t end = ends[brick];
        const std::size_t count = end - begin;
        if (count == 0) {
            continue;
        }
        Mesh sub;
        std::vector<std::uint32_t> old_ids;
        for (std::size_t f = begin; f < end; ++f) {
            Eigen::Vector3i tri;
            for (int k = 0; k < 3; ++k) {
                const std::size_t v = static_cast<std::size_t>(mesh.faces[f][k]);
                if (local_of[v] < 0) {
                    local_of[v] = static_cast<int>(old_ids.size());
                    old_ids.push_back(static_cast<std::uint32_t>(v));
                    sub.vertices.push_back(mesh.vertices[v]);
                }
                tri[k] = local_of[v];
            }
            sub.faces.push_back(tri);
        }
        for (const std::uint32_t v : old_ids) {
            local_of[v] = -1;
        }
        std::vector<std::uint8_t> locked(old_ids.size(), 0U);
        std::unordered_map<PositionKey, std::uint32_t, PositionKeyHash> pinned;
        for (std::size_t i = 0; i < old_ids.size(); ++i) {
            if (shared[old_ids[i]] != 0U) {
                locked[i] = 1U;
                pinned.emplace(PositionKey(sub.vertices[i]), old_ids[i]);
            }
        }
        const double share = static_cast<double>(target) * static_cast<double>(count) /
                             static_cast<double>(std::max<std::size_t>(1, face_total));
        const std::size_t brick_target = static_cast<std::size_t>(std::ceil(share));
        if (brick_target < count) {
            DecimateOptions decimate;
            decimate.target_faces = brick_target;
            decimate.preserve_boundary = preserve_boundary;
            decimate.locked_vertices = &locked;
            decimate_quadric(sub, decimate);
        }

        std::vector<std::uint32_t> result_ids(sub.vertices.size());
        for (std::size_t j = 0; j < sub.vertices.size(); ++j) {
            const auto pin = pinned.find(PositionKey(sub.vertices[j]));
            if (pin != pinned.end()) {
                const auto known = shared_new.find(pin->second);
                if (known != shared_new.end()) {
                    result_ids[j] = known->second;
                } else {
                    result_ids[j] = static_cast<std::uint32_t>(out_vertices.size());
                    shared_new.emplace(pin->second, result_ids[j]);
                    out_vertices.push_back(sub.vertices[j]);
                }
            } else {
                result_ids[j] = static_cast<std::uint32_t>(out_vertices.size());
                out_vertices.push_back(sub.vertices[j]);
            }
        }
        for (const Eigen::Vector3i& tri : sub.faces) {
            out_faces.push_back(Eigen::Vector3i(static_cast<int>(result_ids[sz(tri[0])]),
                                                static_cast<int>(result_ids[sz(tri[1])]),
                                                static_cast<int>(result_ids[sz(tri[2])])));
        }
        begin = end;
    }
    Mesh out;
    out.vertices = out_vertices.take();
    out.faces = out_faces.take();
    return out;
}

constexpr std::uint64_t kDecimationBytesPerFace = 600;

}  // namespace

std::uint64_t estimated_decimation_bytes(std::size_t faces) {
    return static_cast<std::uint64_t>(faces) * kDecimationBytesPerFace;
}

bool whole_mesh_decimation_fits(std::size_t faces, const OocFinishOptions& options) {
    if (options.force_per_brick || faces > options.whole_mesh_max_faces) {
        return false;
    }
    return options.memory_bytes == 0 ||
           estimated_decimation_bytes(faces) <= options.memory_bytes / 2U;
}

Mesh finish_out_of_core_surface(OocSurface surface,
                                const std::function<std::size_t(std::size_t)>& target_of,
                                const OocFinishOptions& options, OocMeshStats* stats) {
    Mesh mesh;
    const bool whole = whole_mesh_decimation_fits(surface.mesh.faces.size(), options);
    if (whole) {
        mesh = std::move(surface.mesh);
        if (options.small_component_fraction > 0.0) {
            remove_small_components(mesh, options.small_component_fraction);
        }
        const std::size_t target = target_of(mesh.faces.size());
        if (target < mesh.faces.size()) {
            DecimateOptions decimate;
            decimate.target_faces = target;
            decimate.preserve_boundary = options.preserve_boundary;
            decimate_quadric(mesh, decimate);
        }
    } else {
        const std::size_t target = target_of(surface.mesh.faces.size());
        if (target < surface.mesh.faces.size()) {
            mesh = decimate_per_brick(surface, target, options.preserve_boundary);
        } else {
            mesh = std::move(surface.mesh);
        }
        if (options.small_component_fraction > 0.0) {
            remove_small_components(mesh, options.small_component_fraction);
        }
    }
    remove_unreferenced_vertices(mesh);
    if (stats != nullptr) {
        *stats = surface.stats;
        stats->per_brick_decimation = !whole;
        stats->final_faces = mesh.faces.size();
    }
    return mesh;
}

// -- pipeline ----------------------------------------------------------------

namespace {

std::atomic<std::uint64_t> g_scratch_counter{0};

/// Brackets a phase for an optional observer.
class Phase {
public:
    Phase(const OocPhaseObserver* observer, std::string name)
        : observer_(observer), name_(std::move(name)) {
        if (observer_ != nullptr && observer_->begin) {
            observer_->begin(name_);
        }
    }
    ~Phase() {
        // Hand freed pages back to the system so the next phase starts from the
        // memory the run actually holds.
        platform::release_free_memory();
        if (observer_ != nullptr && observer_->end) {
            observer_->end(name_);
        }
    }
    Phase(const Phase&) = delete;
    Phase& operator=(const Phase&) = delete;

private:
    const OocPhaseObserver* observer_;
    std::string name_;
};

/// A progress that reports `stage` as given, scaled into [lo, hi] of the whole.
Progress scaled(const Progress& outer, const std::string& stage, double lo, double hi) {
    Progress inner;
    inner.cancelled = outer.cancelled;
    inner.report = [outer, stage, lo, hi](const std::string&, double fraction) {
        outer.update(stage, lo + (hi - lo) * std::min(1.0, std::max(0.0, fraction)));
    };
    return inner;
}

/// The largest brick edge (32, 16 or 8) whose sweep slab fits a third of the
/// budget. A sweep slab spans the whole lattice cross-section and `edge` planes
/// of the state and histogram words, so a large lattice under a small budget
/// needs thinner bricks: without this a 512^3 lattice cannot sweep in 1 GiB.
int choose_brick_edge(const Eigen::Vector3d& bbox_min, const Eigen::Vector3d& bbox_max,
                      int resolution, std::uint64_t limit) {
    if (limit == 0) {
        return 32;
    }
    const GridSpec grid = make_grid(bbox_min, bbox_max, resolution);
    const std::uint64_t plane_bytes = static_cast<std::uint64_t>(grid.nx) *
                                      static_cast<std::uint64_t>(grid.ny) *
                                      static_cast<std::uint64_t>(kSweepTvFields + kHistogramChannels) * 4U;
    for (const int edge : {32, 16}) {
        if (static_cast<std::uint64_t>(edge) * plane_bytes <= limit / 3U) {
            return edge;
        }
    }
    return 8;
}

/// The resumable form of fuse_out_of_core's pipeline: the same phases, with the
/// histogram and the solver state kept on disk under `options.resume_root` and
/// recorded in `options.checkpoint` as each finishes.
///
/// Recorded units: "histogram" (the histogram volume is complete), "state_ready"
/// (the state volume holds the initial field, and the sweeps counter below is
/// valid), "sweeps" (output: sweeps done), and "sweeps_open" (set while a block of
/// sweeps runs: if it is still there on resume the process died inside a sweep and
/// the state volume cannot be trusted).
OocSurface fuse_resumable(const DepthMapReader& reader, const std::vector<BrickCamera>& cameras,
                          const OocFusionOptions& options, const VolumeSpec& spec,
                          core::MemoryBudget& budget, const Progress& progress,
                          const OocPhaseObserver* observer) {
    namespace fs = std::filesystem;
    Checkpoint& cp = *options.checkpoint;
    ScratchDir histogram_scratch = ScratchDir::adopt(options.resume_root / "histogram");
    ScratchDir state_scratch = ScratchDir::adopt(options.resume_root / "state");
    const fs::path histogram_dir = histogram_scratch.path() / "ooc_volume";
    const fs::path state_dir = state_scratch.path() / "ooc_volume";
    const std::string k_histogram = cp.unit_key("histogram");
    const std::string k_state = cp.unit_key("state_ready");
    const std::string k_sweeps = cp.unit_key("sweeps");
    const std::string k_open = cp.unit_key("sweeps_open");

    // The histogram volume is only written, brick by brick, so its cache gets a
    // small budget of its own, as in the plain path.
    std::unique_ptr<core::MemoryBudget> histogram_budget;
    if (budget.limit() != 0) {
        histogram_budget = std::make_unique<core::MemoryBudget>(
            std::max<std::uint64_t>(budget.limit() / 4, 8ULL * 1024ULL * 1024ULL),
            "out-of-core histogram");
    }
    core::MemoryBudget& histogram_cache = histogram_budget ? *histogram_budget : budget;

    // A sweep block that never finished: the state volume is half updated.
    if (cp.done(k_open)) {
        Log::write(LogLevel::Warn,
                   "BuildModel: the interrupted run died inside a sweep; the sweeps start over");
        cp.forget(k_open);
        cp.forget(k_state);
        cp.forget(k_sweeps);
        std::error_code remove_ec;
        fs::remove_all(state_scratch.path(), remove_ec);
        cp.flush();
    }

    std::optional<OutOfCoreVolume> state;
    if (cp.done(k_state)) {
        try {
            state.emplace(OutOfCoreVolume::open(state_dir, budget));
        } catch (const std::exception& e) {
            Log::write(LogLevel::Warn, std::string("BuildModel: the saved solver state cannot be "
                                                   "opened (") + e.what() + "); rebuilding it");
            cp.forget(k_state);
            cp.forget(k_sweeps);
        }
    }
    if (!state) {
        std::optional<OutOfCoreVolume> histogram;
        if (cp.done(k_histogram)) {
            try {
                histogram.emplace(OutOfCoreVolume::open(histogram_dir, histogram_cache));
            } catch (const std::exception& e) {
                Log::write(LogLevel::Warn,
                           std::string("BuildModel: the saved histogram cannot be opened (") +
                               e.what() + "); rebuilding it");
                cp.forget(k_histogram);
            }
        }
        if (!histogram) {
            histogram.emplace(OutOfCoreVolume::create(spec, histogram_scratch, histogram_cache));
            {
                const Phase phase(observer, "histogram");
                BrickHistogramOptions histogram_options;
                histogram_options.truncation_voxels = options.truncation_voxels;
                histogram_options.front_band = options.front_band;
                histogram_options.pixel_step = options.pixel_step;
                accumulate_brick_histograms(*histogram, reader, cameras, histogram_options,
                                            scaled(progress, "build_volume", 0.0, 0.2));
                // Never record the histogram as finished when a cancel arrived during it.
                if (progress.is_cancelled()) {
                    throw CancelledError("fuse_out_of_core: cancelled");
                }
            }
            histogram->flush();
            cp.mark(k_histogram);
            cp.flush();
        } else {
            progress.update("build_volume", 0.2);
        }
        {
            const Phase phase(observer, "initialise");
            state.emplace(make_sweep_volume(*histogram, 0, SweepFunctional::TV, state_scratch,
                                            budget, word_to_float(kUnassigned)));
        }
        histogram.reset();  // its files stay for a sweep restart
        platform::release_free_memory();
        {
            const Phase phase(observer, "initialise");
            fill_unmeasured_field(*state, 0, scaled(progress, "build_volume", 0.2, 0.25));
        }
        state->flush();
        cp.forget(k_sweeps);
        cp.mark(k_state);
        cp.flush();
    }

    {
        const Phase phase(observer, "sweeps");
        int done = 0;
        const std::string recorded = cp.output(k_sweeps);
        if (!recorded.empty()) {
            try {
                done = std::max(0, std::min(options.iterations, std::stoi(recorded)));
            } catch (const std::exception&) {
                done = 0;
            }
        }
        const Progress sweep_progress = scaled(progress, "build_volume", 0.25, 1.0);
        const double step = standard_sweep_step(SweepFunctional::TV);
        const double iterations = static_cast<double>(std::max(1, options.iterations));
        if (done > 0) {
            sweep_progress.update("volume sweeps", static_cast<double>(done) / iterations);
        }
        while (done < options.iterations) {
            const int block_end = std::min(options.iterations, done + kSweepBlock);
            cp.mark(k_open, "1");
            cp.flush();
            for (; done < block_end; ++done) {
                if (progress.is_cancelled()) {
                    // Between two sweeps the state is consistent: record how far it got.
                    state->flush();
                    cp.mark(k_sweeps, std::to_string(done));
                    cp.forget(k_open);
                    cp.flush();
                    throw CancelledError("fuse_out_of_core: cancelled");
                }
                state->sweep(0, SweepFunctional::TV, options.lambda, step, step, 1.0,
                             options.sweep);
                sweep_progress.update("volume sweeps", static_cast<double>(done + 1) / iterations);
            }
            state->flush();
            cp.mark(k_sweeps, std::to_string(done));
            cp.forget(k_open);
            cp.flush();
        }
    }

    const Phase phase(observer, "extract");
    OocMeshOptions mesh_options;
    mesh_options.mask_radius = options.mask_radius;
    OocSurface surface = extract_out_of_core_surface(
        *state, 0, mesh_options, scaled(progress, "extract_surface", 0.0, 0.5));
    // The surface is in memory: nothing on disk is needed any more.
    state.reset();
    histogram_scratch.discard();
    state_scratch.discard();
    return surface;
}

}  // namespace

OocSurface fuse_out_of_core(const DepthMapReader& reader, const std::vector<BrickCamera>& cameras,
                            const Eigen::Vector3d& bbox_min, const Eigen::Vector3d& bbox_max,
                            const OocFusionOptions& options, core::MemoryBudget& outer_budget,
                            const Progress& progress, const OocPhaseObserver* observer) {
    if (cameras.empty()) {
        throw ValueError("fuse_out_of_core: at least one camera is required");
    }
    if (options.iterations < 0) {
        throw ValueError("fuse_out_of_core: iterations must be non-negative");
    }
    if (!(options.lambda > 0.0)) {
        throw ValueError("fuse_out_of_core: lambda must be positive");
    }
    // The volumes get a share of the budget (three quarters of it, at least
    // 12 MiB) rather than all of it: their caches and the sweep slab size
    // themselves from the budget they are given, and the rest is left for the
    // depth maps being read, the growing mesh and the decimation. The share is
    // reserved from the caller's budget for the whole run.
    constexpr std::uint64_t kMinShare = 12ULL * 1024ULL * 1024ULL;
    core::BudgetPermit share;
    std::unique_ptr<core::MemoryBudget> working;
    core::MemoryBudget* budget_ptr = &outer_budget;
    if (outer_budget.limit() != 0) {
        const std::uint64_t bytes = std::min(outer_budget.available_bytes(),
                                             std::max(outer_budget.limit() / 4 * 3, kMinShare));
        share = outer_budget.reserve(bytes, progress, std::chrono::seconds(30));
        working = std::make_unique<core::MemoryBudget>(bytes, "out-of-core model");
        budget_ptr = working.get();
    }
    core::MemoryBudget& budget = *budget_ptr;

    VolumeSpec spec;
    spec.bbox_min = bbox_min;
    spec.bbox_max = bbox_max;
    spec.level_resolution = options.resolution;
    spec.brick = options.brick > 0 ? options.brick : choose_brick_edge(bbox_min, bbox_max, options.resolution, budget.limit());
    spec.layout = BrickLayout::Histogram;

    if (options.checkpoint != nullptr) {
        return fuse_resumable(reader, cameras, options, spec, budget, progress, observer);
    }

    const std::uint64_t serial = g_scratch_counter.fetch_add(1);
    const std::string tag = "ooc-model-" + std::to_string(serial);
    ScratchDir state_scratch(options.project_path, tag + "-state");
    std::optional<OutOfCoreVolume> state;
    {
        ScratchDir histogram_scratch(options.project_path, tag + "-histogram");
        // The histogram volume is only written, brick by brick, so its cache gets
        // a small budget of its own: the caches are the largest resident part of
        // the run and a bigger one buys little here.
        std::unique_ptr<core::MemoryBudget> histogram_budget;
        if (budget.limit() != 0) {
            histogram_budget = std::make_unique<core::MemoryBudget>(
                std::max<std::uint64_t>(budget.limit() / 4, 8ULL * 1024ULL * 1024ULL),
                "out-of-core histogram");
        }
        OutOfCoreVolume histogram = OutOfCoreVolume::create(
            spec, histogram_scratch, histogram_budget ? *histogram_budget : budget);
        {
            const Phase phase(observer, "histogram");
            BrickHistogramOptions histogram_options;
            histogram_options.truncation_voxels = options.truncation_voxels;
            histogram_options.front_band = options.front_band;
            histogram_options.pixel_step = options.pixel_step;
            accumulate_brick_histograms(histogram, reader, cameras, histogram_options,
                                        scaled(progress, "build_volume", 0.0, 0.2));
        }
        const Phase phase(observer, "initialise");
        state.emplace(make_sweep_volume(histogram, 0, SweepFunctional::TV, state_scratch, budget,
                                        word_to_float(kUnassigned)));
    }
    platform::release_free_memory();  // the histogram volume is gone by now
    {
        const Phase phase(observer, "initialise");
        fill_unmeasured_field(*state, 0, scaled(progress, "build_volume", 0.2, 0.25));
    }
    {
        const Phase phase(observer, "sweeps");
        run_sweeps(*state, 0, SweepFunctional::TV, options.iterations, options.lambda,
                   options.sweep, scaled(progress, "build_volume", 0.25, 1.0));
    }
    const Phase phase(observer, "extract");
    OocMeshOptions mesh_options;
    mesh_options.mask_radius = options.mask_radius;
    return extract_out_of_core_surface(*state, 0, mesh_options,
                                       scaled(progress, "extract_surface", 0.0, 0.5));
}

}  // namespace alphashape::meshing
