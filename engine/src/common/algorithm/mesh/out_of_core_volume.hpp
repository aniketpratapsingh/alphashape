#pragma once

// A volume lattice stored as bricks on disk.
//
// A fusion volume at 512^3 or more cannot sit in memory next to the depth maps
// that feed it. OutOfCoreVolume splits the lattice into cubic bricks, keeps
// only bricks that matter (active ones) as files under a scratch tree, and
// holds a small, budget-bounded set of them resident at a time.
//
// Layouts. A brick holds one 32-bit word per channel per voxel:
//   Field      one float per voxel (a scalar field).
//   Histogram  ten u32 per voxel: eight bin counts of the clamped signed
//              distance, then a count of samples that fell beyond +1
//              truncation (free space in front of the surface) and one of
//              samples below -1 (behind it). See brick_histogram.hpp.
//
// Bricks. The edge is 32 voxels, or 64 once level_resolution reaches 1024; the
// default brick edge of 32 is promoted by that rule in create(), any other
// power of two between 8 and 128 is used as given. The lattice of level L is
// the level-0 lattice halved L times (rounded up); its voxel edge doubles per
// level. Bricks at the lattice end are padded to a full brick on disk, but
// block reads and writes only expose voxels inside the lattice.
//
// Activity. A brick is either active (it has a file once written) or inactive
// (no file). An inactive brick reads as zero words: 0.0F in a Field volume,
// zero counts in a Histogram volume. Writing into an inactive brick activates
// it.
//
// On disk (under the root directory):
//   brick_index.json         manifest: spec, per-level lattice and brick counts
//   occupancy_L<l>.bin       one bit per brick (LSB first, z-major, then y, x)
//   stats_L<l>.bin           per brick: float min, float max (+inf/-inf = unset)
//   L<l>/b_<bx>_<by>_<bz>.brk  "BRK1" header + zlib stream of the words
//   L<l>/b_<bx>_<by>_<bz>.st   sweep layouts only: the solver-state words of the
//                              brick, raw (no compression), 16-byte header. The
//                              .brk then holds just the ten histogram words, and
//                              a sweep, which only changes the state, rewrites
//                              only the .st file.
// Every file is written to a temporary name and renamed into place.
//
// Memory. Resident bricks are held in an LRU cache whose size is a fraction of
// the MemoryBudget; each resident brick owns a BudgetPermit. Evicting a dirty
// brick writes it first. All public methods lock one recursive mutex, so a
// visitor may call back into the volume.

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

#include <Eigen/Core>

#include "base/algorithm/voxel_grid.hpp"
#include "base/io/scratch_dir.hpp"
#include "common/core/memory_budget.hpp"

namespace alphashape::meshing {

constexpr int kHistogramBins = 8;
/// Bin counts plus the in-front and behind counters.
constexpr int kHistogramChannels = kHistogramBins + 2;

/// Words per voxel of the solver state kept after the histogram: u, u-bar and
/// the three dual components for TV; plus w (3), w-bar (3) and the symmetric
/// dual q (6) for TGV. See volume_sweep.hpp.
constexpr int kSweepTvFields = 5;
constexpr int kSweepTgvFields = 17;

enum class BrickLayout : std::uint32_t {
    Field = 0,
    Histogram = 1,
    /// Histogram words, then the kSweepTvFields floats of a TV sweep.
    HistogramTv = 2,
    /// Histogram words, then the kSweepTgvFields floats of a TGV sweep.
    HistogramTgv = 3
};

enum class SweepFunctional { TV, TGV };

struct SweepOptions {
    /// Bricks along z per slab. Lowered automatically when the working set of a
    /// slab would not fit in a third of the memory budget.
    int bands = 4;
    /// Dual ball radii of the TGV-2 functional (first-order and second-order
    /// term). Ignored by TV, whose dual ball has radius one.
    double alpha1 = 1.0;
    double alpha0 = 2.0;
};

struct VolumeSpec {
    Eigen::Vector3d bbox_min = Eigen::Vector3d::Zero();
    Eigen::Vector3d bbox_max = Eigen::Vector3d::Ones();
    /// Voxels along the longest axis at level 0.
    int level_resolution = 512;
    int brick = 32;
    int levels = 1;
    float iso = 0.0F;
    BrickLayout layout = BrickLayout::Field;
};

/// Lattice extent or brick count along each axis.
struct VolumeDims {
    int x = 0;
    int y = 0;
    int z = 0;
    std::size_t total() const {
        return static_cast<std::size_t>(x) * static_cast<std::size_t>(y) *
               static_cast<std::size_t>(z);
    }
};

/// A brick and the voxels of it that lie inside the lattice.
struct BlockInfo {
    int bx = 0;
    int by = 0;
    int bz = 0;
    int x0 = 0;  ///< lattice coordinate of the brick's first voxel
    int y0 = 0;
    int z0 = 0;
    int nx = 0;  ///< extent inside the lattice (smaller than the edge at the end)
    int ny = 0;
    int nz = 0;
};

struct BrickStats {
    bool valid = false;
    float min = 0.0F;
    float max = 0.0F;
};

class OutOfCoreVolume {
public:
    /// Create an empty volume (no active bricks) under `scratch`. `budget` must
    /// outlive the volume. Throws ValueError for an invalid spec.
    static OutOfCoreVolume create(const VolumeSpec& requested, ScratchDir& scratch,
                                  core::MemoryBudget& budget);

    /// Open a volume written by an earlier create() (after flush() or
    /// destruction). Throws ProjectIOError for a missing or malformed index.
    static OutOfCoreVolume open(const std::filesystem::path& directory,
                                core::MemoryBudget& budget);

    OutOfCoreVolume(OutOfCoreVolume&&) noexcept;
    OutOfCoreVolume& operator=(OutOfCoreVolume&&) noexcept;
    OutOfCoreVolume(const OutOfCoreVolume&) = delete;
    OutOfCoreVolume& operator=(const OutOfCoreVolume&) = delete;
    ~OutOfCoreVolume();

    /// The spec with the brick edge rule applied.
    const VolumeSpec& spec() const;
    int level_resolution() const;
    int brick_edge() const;
    int channels() const;
    const std::filesystem::path& root() const;

    /// The lattice of `level` as a grid (origin, voxel edge and extent).
    GridSpec grid(int level) const;
    /// Bricks along each axis at `level`.
    VolumeDims brick_count(int level) const;
    /// Linear brick index, z-major then y then x.
    std::size_t brick_linear(int level, int bx, int by, int bz) const;

    bool brick_active(int level, int bx, int by, int bz) const;
    /// Activate (zero-filled until written) or deactivate (file removed, data
    /// dropped) a brick.
    void set_brick_active(int level, int bx, int by, int bz, bool active);
    std::size_t active_brick_count(int level) const;

    /// Read the box [x0, x0+nx) x [y0, y0+ny) x [z0, z0+nz) of a Field volume,
    /// x fastest. Throws ValueError outside the lattice or on a Histogram
    /// volume.
    std::vector<float> read_block(int level, int x0, int y0, int z0, int nx, int ny,
                                  int nz) const;
    /// Write a box; every brick it touches becomes active.
    void write_block(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                     const std::vector<float>& values);

    /// As read_block / write_block for a Histogram volume; `channels()` words
    /// per voxel, interleaved.
    std::vector<std::uint32_t> read_counts(int level, int x0, int y0, int z0, int nx, int ny,
                                           int nz) const;
    void write_counts(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                      const std::vector<std::uint32_t>& values);

    /// Read or write channels [first_channel, first_channel + channel_count) of
    /// the box, interleaved per voxel; the other channels are left alone. Any
    /// non-Field layout. Writing activates the bricks it touches.
    std::vector<std::uint32_t> read_words(int level, int x0, int y0, int z0, int nx, int ny,
                                          int nz, int first_channel, int channel_count) const;
    void write_words(int level, int x0, int y0, int z0, int nx, int ny, int nz,
                     int first_channel, int channel_count,
                     const std::vector<std::uint32_t>& values);

    /// One primal-dual iteration over every active brick of `level`, streamed
    /// in z slabs. The volume must have the HistogramTv layout for TV and the
    /// HistogramTgv layout for TGV. See volume_sweep.hpp for the scheme.
    void sweep(int level, SweepFunctional functional, double lambda, double tau, double sigma,
               double theta, const SweepOptions& options = {});

    /// The memory budget the volume was created with.
    core::MemoryBudget& memory_budget() const;

    /// Add one to each word `slots[i]` of an active brick (a word index inside
    /// the brick: voxel * channels + channel). Histogram volumes only.
    void accumulate(int level, int bx, int by, int bz, const std::uint32_t* slots,
                    std::size_t count);

    /// Visit the active bricks of `level` in z, then y, then x order.
    using BlockVisitor = std::function<void(const BlockInfo&)>;
    void foreach_brick(int level, const BlockVisitor& fn) const;
    void foreach_block(int level, const BlockVisitor& fn) const;

    /// Min and max of the float field over the in-lattice voxels of every
    /// active brick, persisted by flush(). Field volumes only.
    void compute_brick_stats(int level);
    /// The stats of a brick; invalid when never computed or written since.
    BrickStats brick_stats(int level, int bx, int by, int bz) const;

    /// Write dirty bricks, occupancy bitmaps, stats and the manifest.
    void flush();
    /// Bytes of brick files currently on disk (flushes first).
    std::uint64_t disk_bytes();

private:
    struct Impl;
    explicit OutOfCoreVolume(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace alphashape::meshing
