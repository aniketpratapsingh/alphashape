#pragma once

// An on-disk point cloud store, for clouds that do not fit in memory.
//
// The store keeps one fixed-size record per point. A record carries every
// attribute a PointCloud can hold (position, normal, colour, confidence, class,
// selection flag, source camera and the LAS-only attributes) plus the point's
// integer cell key, so a consumer can stream the cloud in bounded chunks and
// never needs the whole thing resident.
//
// Two orders are supported:
//
//   Insertion  records stay in the order they were appended (a loaded or
//              imported cloud keeps its order exactly).
//   CellKey    records are sorted by cell key, the integer voxel
//              floor(position / cell_size) per axis, compared lexicographically
//              (x, then y, then z). Ties keep their append order. finalize()
//              sorts with an external merge sort whose runs are bounded by the
//              memory budget, then writes a sparse cell index so one cell can be
//              found without scanning the file. A caller that already appends in
//              key order says so (sorted_input) and skips the sort.
//
// Layout on disk (all integers little-endian on the platforms the engine
// supports; the files are not portable to big-endian hosts):
//
//   <root>/records.aps   64-byte header ("APS1"), then count * record_size bytes
//   <root>/cells.idx     CellKey order only: header, then one (key, first
//                        record) entry per `stride` records
//   <root>/manifest.txt  key=value lines (version, count, record size,
//                        attribute mask, cell size, order, index size)
//
// Every file is written under a temporary name and renamed, the manifest last,
// so a store that has a manifest is complete; open() refuses anything else.
//
// Thread-safety: a finalised store is read-only. Its const methods may be
// called concurrently (each call opens its own stream). create(), append() and
// finalize() belong to one writer thread.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <vector>

#include "model/mesh/point_cloud.hpp"

namespace alphashape {

/// The integer voxel a point belongs to. Ordered lexicographically.
struct CloudCellKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;

    bool operator==(const CloudCellKey& o) const { return x == o.x && y == o.y && z == o.z; }
    bool operator!=(const CloudCellKey& o) const { return !(*this == o); }
    bool operator<(const CloudCellKey& o) const {
        if (x != o.x) return x < o.x;
        if (y != o.y) return y < o.y;
        return z < o.z;
    }
};

/// floor(position / cell_size) per axis.
CloudCellKey cloud_cell_key(const Eigen::Vector3d& position, double cell_size);

/// Optional attribute blocks a store can carry. Positions are always present.
namespace cloud_attr {
constexpr std::uint32_t kNormals = 1U << 0U;
constexpr std::uint32_t kColours = 1U << 1U;
constexpr std::uint32_t kConfidence = 1U << 2U;
constexpr std::uint32_t kClasses = 1U << 3U;
constexpr std::uint32_t kSelected = 1U << 4U;
constexpr std::uint32_t kSourceCamera = 1U << 5U;
constexpr std::uint32_t kIntensity = 1U << 6U;
constexpr std::uint32_t kGpsTime = 1U << 7U;
constexpr std::uint32_t kReturnNumber = 1U << 8U;
constexpr std::uint32_t kNumberOfReturns = 1U << 9U;
constexpr std::uint32_t kLasFlags = 1U << 10U;
constexpr std::uint32_t kScannerChannel = 1U << 11U;
constexpr std::uint32_t kScanAngle = 1U << 12U;
constexpr std::uint32_t kUserData = 1U << 13U;
constexpr std::uint32_t kPointSourceId = 1U << 14U;
constexpr std::uint32_t kNir = 1U << 15U;
constexpr std::uint32_t kAll = (1U << 16U) - 1U;
}  // namespace cloud_attr

/// The attribute mask of an in-memory cloud: a bit per non-empty vector.
std::uint32_t cloud_attributes_of(const PointCloud& cloud);

/// Bytes one point costs in memory for the attributes in `mask` (what
/// read_all_bounded() budgets against).
std::uint64_t cloud_bytes_per_point(std::uint32_t mask);

/// Bytes of one on-disk record.
constexpr std::size_t kCloudRecordBytes = 96;

/// Sorts fixed-size records by their leading 24-byte cell key (three int64,
/// lexicographic), stably, in runs bounded by `run_bytes` of memory. Runs that do
/// not fit are spilled to files under `dir` and merged back with a k-way merge.
/// The record layout is the caller's, except that bytes [0, 24) are the key.
class RecordSorter {
public:
    class Reader {
    public:
        virtual ~Reader() = default;
        /// The next record in key order into `out` (record_size bytes); false at the end.
        virtual bool next(std::uint8_t* out) = 0;
    };

    RecordSorter(std::filesystem::path dir, std::size_t record_size, std::uint64_t run_bytes);
    ~RecordSorter();
    RecordSorter(const RecordSorter&) = delete;
    RecordSorter& operator=(const RecordSorter&) = delete;

    /// Add one record (record_size bytes).
    void add(const std::uint8_t* record);
    std::uint64_t count() const;
    /// Number of runs spilled to disk so far.
    std::size_t spilled_runs() const;
    /// Sort what was added and return a reader over it. Call once; no add() after.
    std::unique_ptr<Reader> finish();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class PointCloudStore {
public:
    enum class Order : std::uint32_t { Insertion = 0, CellKey = 1 };

    struct Options {
        /// The attribute blocks the store carries (cloud_attr bits).
        std::uint32_t attributes = 0;
        Order order = Order::Insertion;
        /// Cell edge for the cell key; must be > 0 for CellKey order.
        double cell_size = 1.0;
        /// CellKey order only: the caller appends in key order already (checked
        /// on every append), so finalize() has nothing to sort.
        bool sorted_input = false;
    };

    /// Called once per chunk by foreach_chunk(); `part` is valid only for the call.
    /// `first` is the index of the chunk's first point in the store's order.
    using ChunkVisitor = std::function<void(const PointCloud& part, std::uint64_t first)>;

    /// Create a store under `root` (made if missing) in the writing state.
    /// `budget_bytes` bounds the memory the sort and the write buffers use
    /// (0 = a 256 MiB default). Throws ValueError for invalid options and
    /// ProjectIOError when the directory cannot be created.
    static std::shared_ptr<PointCloudStore> create(const std::filesystem::path& root,
                                                   std::uint64_t budget_bytes,
                                                   const Options& options);

    /// Open a finalised store. Throws ProjectIOError when the manifest or the
    /// records file is missing, malformed or disagrees with the manifest.
    static std::shared_ptr<PointCloudStore> open(const std::filesystem::path& root,
                                                 std::uint64_t budget_bytes);

    ~PointCloudStore();
    PointCloudStore(const PointCloudStore&) = delete;
    PointCloudStore& operator=(const PointCloudStore&) = delete;

    /// Append every point of `part`. Each attribute vector the store carries must
    /// be present in `part` with one entry per point; vectors the store does not
    /// carry are ignored. Keys are computed from the positions. Throws
    /// ValueError on a mismatch, on a store that is already finalised, and (with
    /// sorted_input) on a point whose key sorts before the previous one.
    void append(const PointCloud& part);
    /// As above with explicit keys, one per point of `part`.
    void append(const PointCloud& part, const std::vector<CloudCellKey>& keys);

    /// Finish writing: sort (CellKey order), write the index and the manifest and
    /// move the store to the read-only state. Idempotent.
    void finalize();
    bool finalised() const;

    /// Number of points.
    std::uint64_t size() const;
    std::uint32_t attributes() const;
    Order order() const;
    double cell_size() const;
    const std::filesystem::path& root() const;
    std::uint64_t memory_budget() const;
    /// Bytes of the records file on disk.
    std::uint64_t disk_bytes() const;

    /// Visit every record exactly once, in the store's order, in chunks of at
    /// most `max_points` points. Throws ValueError for max_points == 0 and
    /// ProjectIOError on a read failure.
    void foreach_chunk(std::size_t max_points, const ChunkVisitor& fn) const;

    /// Points [first, first + count) (clamped to the end) as an in-memory cloud.
    PointCloud read_range(std::uint64_t first, std::uint64_t count) const;

    /// Every point whose cell key equals `key`; needs CellKey order. Uses the
    /// sparse cell index, so only the stretch around the cell is read.
    PointCloud read_cell(const CloudCellKey& key) const;

    /// The cell key of each point of [first, first + count), in the store's order.
    std::vector<CloudCellKey> read_keys(std::uint64_t first, std::uint64_t count) const;

    /// The whole cloud in memory. Throws BudgetError when it would take more than
    /// `budget_bytes` (cloud_bytes_per_point(attributes()) per point).
    PointCloud read_all_bounded(std::uint64_t budget_bytes) const;

private:
    struct Impl;
    explicit PointCloudStore(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

/// Wrap a finalised store (and the scratch tree that holds it, may be null) in a
/// store-backed PointCloud: every vector empty, the handle set.
PointCloud make_store_backed_cloud(std::shared_ptr<PointCloudStore> store,
                                   std::shared_ptr<ScratchDir> scratch);

}  // namespace alphashape
