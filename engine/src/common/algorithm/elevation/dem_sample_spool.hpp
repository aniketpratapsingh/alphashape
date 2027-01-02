#pragma once

// Bounded-memory storage for the plane-frame samples BuildDem rasterises.
//
// A depth-map or dense-cloud source can yield hundreds of millions of samples,
// far more than the memory limit allows to hold at once. SampleSpool keeps the
// samples in memory up to a byte cap and, once that cap is reached, appends them
// to a file in a scratch directory instead. Everything that consumes the samples
// then streams them in bounded chunks: the extent and resolution passes read the
// spool sequentially, and TileBuckets redistributes them by output tile so the
// per-tile aggregation reads one tile's samples at a time.
//
// A spool that never reaches its cap behaves as a plain vector: take_all()
// hands the vector over and nothing touches the disk.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "base/io/scratch_dir.hpp"
#include "base/platform/page_allocator.hpp"
#include "common/algorithm/elevation/dem_sources.hpp"

namespace alphashape::elevation {

/// One sample in the plane frame: plane (x, y) plus its height and weight.
struct PlaneSample {
    Eigen::Vector2d p = Eigen::Vector2d::Zero();
    double h = 0.0;
    float confidence = 1.0F;
    /// True when the depth map's provenance flag says the post-filter repair
    /// pass synthesised this pixel. Repaired samples never displace measured
    /// ones: they only speak for a cell nothing measured (see the median rule).
    bool repaired = false;
};

/// Sample buffers are page-backed on macOS so a freed one returns its memory at once
/// (see base/platform/page_allocator.hpp).
using SampleVector = platform::PageVector<PlaneSample>;

class SampleSpool {
public:
    /// Called with consecutive chunks [begin, end) of samples, in insertion order.
    using ChunkFn = std::function<void(const PlaneSample* begin, const PlaneSample* end)>;

    /// `memory_bytes` caps the in-memory samples; 0 means never spill. `clip`,
    /// when set, drops samples whose plane position lies outside it as they are
    /// pushed. `project_path` places the scratch directory (empty = system temp).
    SampleSpool(std::uint64_t memory_bytes, std::filesystem::path project_path,
                std::optional<PlaneRect> clip);

    void push(const PlaneSample& sample);

    /// Samples offered to push(), before the clip.
    std::size_t offered() const { return offered_; }
    /// Samples kept.
    std::size_t size() const { return total_; }
    bool spilled() const { return spilled_; }

    /// Move the in-memory tail to disk (when spilled) so the spool can be read.
    void finish();

    /// Visit every kept sample in insertion order, in chunks of bounded size.
    void for_each_chunk(const ChunkFn& fn) const;

    /// The samples as one vector. Only a spool that never spilled is cheap; a
    /// spilled one reads the whole file back.
    SampleVector take_all();

    /// The scratch directory (created on first use).
    ScratchDir& scratch();

    /// Delete the spill file once nothing reads it any more.
    void discard_file();

private:
    void spill_memory();

    std::uint64_t cap_samples_;
    std::filesystem::path project_path_;
    std::optional<PlaneRect> clip_;
    SampleVector memory_;
    std::unique_ptr<ScratchDir> scratch_;
    std::filesystem::path file_;
    std::ofstream out_;
    std::size_t offered_ = 0;
    std::size_t total_ = 0;
    bool spilled_ = false;
};

/// Distributes samples over `count` buckets (output tiles), each backed by an
/// append-only file, with a bounded in-memory write buffer.
class TileBuckets {
public:
    TileBuckets(const std::filesystem::path& directory, std::size_t count,
                std::uint64_t buffer_bytes);

    void add(std::size_t bucket, const PlaneSample& sample);
    /// Flush the buffers; add() must not be called afterwards.
    void finish();
    /// The samples of one bucket, in the order they were added.
    SampleVector read(std::size_t bucket) const;

private:
    void flush_all();
    std::filesystem::path path_of(std::size_t bucket) const;

    std::filesystem::path directory_;
    std::size_t cap_samples_;
    std::size_t buffered_ = 0;
    std::vector<SampleVector> buffers_;
    std::vector<std::uint8_t> written_;
};

}  // namespace alphashape::elevation
