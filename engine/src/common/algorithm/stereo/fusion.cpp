#include "common/algorithm/stereo/fusion.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#ifdef _OPENMP
#include <omp.h>
#include <optional>
#endif
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape::stereo {
namespace {

/// One back-projected depth-map sample. `normal` is already in the chunk-local
/// (world) frame; `colour` is RGB in [0, 255]; `footprint` is the sample's
/// world-space pixel footprint (depth / f), or -1 when f is degenerate.
struct Sample {
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    Eigen::Vector3f normal = Eigen::Vector3f::Zero();
    float colour[3] = {0.0F, 0.0F, 0.0F};
    float footprint = -1.0F;
    float confidence = 0.0F;
    bool has_colour = false;
    /// Synthesised by the post-filter repair pass rather than measured by the
    /// search. Such a sample is still merged (it is the only evidence some
    /// voxels have) but it carries a fraction of a measured sample's weight, so
    /// where both describe one voxel the measurement dominates the support.
    bool repaired = false;
};

/// Weight of one repaired sample relative to one measured sample in the merged
/// point cloud. A repaired depth is a plane's guess, so it must not outvote a
/// measurement; it is still merged, because for some voxels it is the only
/// evidence there is. Applied as a fraction of a MEASURED SAMPLE'S OWN weight
/// (support 1), not of the filtered confidence, so a repaired pixel can never
/// exceed a measured one whatever the filter's scale. 0.1 keeps a lone repaired
/// point above min_confidence 0 (so it still appears) while ten measured
/// samples outweigh a hundred repaired ones.
constexpr double kRepairedFusionWeight = 0.1;

/// Voxel grid key = floor(world / voxel) per axis.
struct VoxelKey {
    std::int64_t x = 0;
    std::int64_t y = 0;
    std::int64_t z = 0;

    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    /// Lexicographic, so a sorted key list gives a deterministic output order.
    bool operator<(const VoxelKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

struct VoxelKeyHash {
    std::size_t operator()(const VoxelKey& k) const noexcept {
        std::uint64_t h = 1469598103934665603ULL;  // FNV-1a offset basis
        const std::uint64_t parts[3] = {static_cast<std::uint64_t>(k.x),
                                        static_cast<std::uint64_t>(k.y),
                                        static_cast<std::uint64_t>(k.z)};
        for (std::uint64_t v : parts) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 1099511628211ULL;
        }
        return static_cast<std::size_t>(h);
    }
};

struct VoxelAccumulator {
    Eigen::Vector3d position_sum = Eigen::Vector3d::Zero();
    Eigen::Vector3f normal_sum = Eigen::Vector3f::Zero();
    double colour_sum[3] = {0.0, 0.0, 0.0};
    double confidence_sum = 0.0;
    std::int64_t count = 0;
    std::int64_t colour_count = 0;
};

void accumulate(VoxelAccumulator& acc, const Sample& s) {
    acc.position_sum += s.position;
    acc.normal_sum += s.normal;
    if (s.has_colour) {
        acc.colour_sum[0] += static_cast<double>(s.colour[0]);
        acc.colour_sum[1] += static_cast<double>(s.colour[1]);
        acc.colour_sum[2] += static_cast<double>(s.colour[2]);
        ++acc.colour_count;
    }
    acc.confidence_sum += static_cast<double>(s.confidence);
    ++acc.count;
}

std::int64_t floor_div(double v, double voxel) {
    return static_cast<std::int64_t>(std::floor(v / voxel));
}

/// Mean of the `ds`x`ds` full-resolution block covering depth-map pixel
/// (i, j). A 1-channel image is replicated to RGB; >=3 channels use the first
/// three.
void block_colour(const Image& image, int i, int j, int ds, float out[3]) {
    const int used = image.channels() >= 3 ? 3 : 1;
    const int x0 = i * ds;
    const int y0 = j * ds;
    double sum[3] = {0.0, 0.0, 0.0};
    for (int dy = 0; dy < ds; ++dy) {
        for (int dx = 0; dx < ds; ++dx) {
            for (int c = 0; c < used; ++c) {
                sum[c] += static_cast<double>(image.at(x0 + dx, y0 + dy, c));
            }
        }
    }
    const double n = static_cast<double>(ds) * static_cast<double>(ds);
    for (int c = 0; c < used; ++c) {
        out[c] = static_cast<float>(sum[c] / n);
    }
    if (used == 1) {
        out[1] = out[0];
        out[2] = out[0];
    }
}

void push_colour(PointCloud& cloud, double mean) {
    const long rounded = std::lround(mean);
    const long clamped = rounded < 0 ? 0 : (rounded > 255 ? 255 : rounded);
    cloud.colours.push_back(static_cast<std::uint8_t>(clamped));
}


/// Back-project rows [row_begin, row_end) of `map` into `out`, in row-major pixel
/// order. Shared by the in-memory fusion (one call per map) and the out-of-core
/// fusion (one call per band), so both produce the same samples in the same order.
void back_project_rows(const FusionInput& in, const DepthMap& map, const Image* photo,
                       bool want_colour, bool use_normals, float min_confidence, int row_begin,
                       int row_end, std::vector<Sample>& out) {
    const int ds = map.downscale;
    const Eigen::Matrix3d Rt = in.R.transpose();
    for (int j = row_begin; j < row_end; ++j) {
        for (int ii = 0; ii < map.width; ++ii) {
            const std::size_t idx =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(map.width) +
                static_cast<std::size_t>(ii);
            const float depth = map.depths[idx];
            if (!(depth > 0.0F)) {  // -1 sentinel and 0 both mean "no depth"
                continue;
            }
            // An UNFILTERED map carries no confidence buffer at all (a map
            // checkpointed by a cancelled BuildDepthMaps, or a map that was
            // never cross-view filtered). Treating that as confidence 0
            // would silently drop every point of it under any
            // min_confidence > 0, which is not what "unfiltered" means: the
            // absence of a measurement is not a failing measurement. Such a
            // map passes the filter untouched; BuildPointCloud logs a
            // warning so the caller knows the filter could not judge it.
            const bool unfiltered = map.confidence.empty();
            const float conf = unfiltered ? 0.0F : map.confidence[idx];
            if (!unfiltered && conf < min_confidence) {
                continue;
            }
            // A repaired pixel IS a filtered one at low confidence; it passes
            // the filter's gate only when min_confidence admits 0.25.

            Sample s;
            const Eigen::Vector2d centre(static_cast<double>(ii) + 0.5,
                                         static_cast<double>(j) + 0.5);
            const Eigen::Vector3d ray = in.calibration.unproject(centre);
            const Eigen::Vector3d p_cam = static_cast<double>(depth) * ray;
            s.position = Rt * (p_cam - in.t);

            if (use_normals) {
                const Eigen::Vector3f n_cam(map.normals[idx * 3 + 0],
                                            map.normals[idx * 3 + 1],
                                            map.normals[idx * 3 + 2]);
                s.normal = (Rt * n_cam.cast<double>()).cast<float>();
            }
            s.repaired = !map.flags.empty() && (map.flags[idx] & kDepthRepairedFlag) != 0;
            s.confidence = s.repaired ? static_cast<float>(kRepairedFusionWeight) : conf;
            if (std::abs(in.calibration.f) > 1e-12) {
                s.footprint = static_cast<float>(static_cast<double>(depth) / in.calibration.f);
            }
            if (want_colour) {
                float c[3] = {0.0F, 0.0F, 0.0F};
                block_colour(*photo, ii, j, ds, c);
                s.colour[0] = c[0];
                s.colour[1] = c[1];
                s.colour[2] = c[2];
                s.has_colour = true;
            }
            out.push_back(s);
        }
    }
}

}  // namespace

/// The map one FusionInput describes: borrowed from `map`, or fetched from its
/// reader (borrowed again for an in-memory set, assembled for a store). Holds at
/// most one map, so a pass over many inputs keeps one map resident.
class InputMap {
public:
    explicit InputMap(const FusionInput& in) {
        if (in.map != nullptr) {
            ptr_ = in.map;
        } else if (in.reader != nullptr) {
            view_.emplace(*in.reader, in.camera_id);
            ptr_ = &view_->get();
        }
    }
    InputMap(const InputMap&) = delete;
    InputMap& operator=(const InputMap&) = delete;

    /// Null when the input names neither a map nor a reader.
    const DepthMap* get() const { return ptr_; }

private:
    std::optional<MapView> view_;
    const DepthMap* ptr_ = nullptr;
};

/// Automatic voxel size: the median world-space pixel footprint across every
/// valid sample (depth / f per map), computed from the depth buffers alone so no
/// Sample needs to exist yet. The admission tests and the float rounding mirror
/// the back-projection exactly, so the value equals the median over the samples
/// it would produce. 0.0 when no sample yields a footprint.
double auto_voxel_size(const std::vector<FusionInput>& inputs, float min_confidence) {
    std::vector<float> footprints;
    for (const FusionInput& in : inputs) {
        if (!(std::abs(in.calibration.f) > 1e-12)) {
            continue;  // footprint stays -1 for every sample of this map
        }
        const InputMap resolved(in);
        const DepthMap& map = *resolved.get();
        const bool unfiltered = map.confidence.empty();
        for (std::size_t idx = 0; idx < map.depths.size(); ++idx) {
            const float depth = map.depths[idx];
            if (!(depth > 0.0F)) {
                continue;
            }
            if (!unfiltered && map.confidence[idx] < min_confidence) {
                continue;
            }
            const float footprint =
                static_cast<float>(static_cast<double>(depth) / in.calibration.f);
            if (footprint > 0.0F) {
                footprints.push_back(footprint);
            }
        }
    }
    if (footprints.empty()) {
        return 0.0;
    }
    const std::size_t mid = footprints.size() / 2;
    std::nth_element(footprints.begin(), footprints.begin() + static_cast<std::ptrdiff_t>(mid),
                     footprints.end());
    const float hi = footprints[mid];
    if (footprints.size() % 2 == 1) {
        return static_cast<double>(hi);
    }
    const float lo = *std::max_element(footprints.begin(), footprints.begin() + static_cast<std::ptrdiff_t>(mid));
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

/// The full-resolution photo must cover the depth map's full resolution and
/// carry at least one channel. Shared by the preloaded and the on-demand path.
void validate_image(const Image& image, const DepthMap& map, const std::string& prefix) {
    const std::size_t need_w = static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.downscale);
    const std::size_t need_h = static_cast<std::size_t>(map.height) * static_cast<std::size_t>(map.downscale);
    if (static_cast<std::size_t>(image.width()) < need_w ||
        static_cast<std::size_t>(image.height()) < need_h) {
        throw ValueError(prefix + "image is smaller than the depth map's full resolution");
    }
    if (image.channels() < 1) {
        throw ValueError(prefix + "image has no channels");
    }
}

/// Validate one input and return its map's sample count check flags. Throws
/// ValueError on any structural inconsistency.
void validate_input(const FusionInput& in, const DepthMap* resolved, std::size_t index) {
    const std::string prefix = "stereo::fuse_depth_maps: input " + std::to_string(index) + ": ";
    if (resolved == nullptr) {
        throw ValueError(prefix + "null depth map");
    }
    const DepthMap& map = *resolved;
    if (map.width <= 0 || map.height <= 0) {
        throw ValueError(prefix + "depth map has non-positive size");
    }
    if (map.downscale < 1) {
        throw ValueError(prefix + "depth map has invalid downscale");
    }
    if (in.calibration.width != map.width || in.calibration.height != map.height) {
        throw ValueError(prefix + "calibration size does not match the depth map");
    }
    const std::size_t pixels = static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height);
    if (map.depths.size() != pixels) {
        throw ValueError(prefix + "depth buffer size does not match the map");
    }
    if (!map.normals.empty() && map.normals.size() != pixels * 3) {
        throw ValueError(prefix + "normal buffer size does not match the map");
    }
    if (!map.confidence.empty() && map.confidence.size() != pixels) {
        throw ValueError(prefix + "confidence buffer size does not match the map");
    }
    if (!map.flags.empty() && map.flags.size() != pixels) {
        throw ValueError(prefix + "flags buffer size does not match the map");
    }
    if (in.image != nullptr) {
        validate_image(*in.image, map, prefix);
    }
}

/// What the inputs allow the fused cloud to carry.
struct FusionPlan {
    bool use_normals = false;
    bool all_confidence = false;
    bool coloured = false;
};

/// Validate every input and decide which attributes the fused cloud carries.
FusionPlan plan_fusion(const std::vector<FusionInput>& inputs, const FusionOptions& options) {
    bool any_normals = false;
    bool all_normals = !inputs.empty();
    bool all_confidence = !inputs.empty();
    bool all_image = !inputs.empty();
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const InputMap resolved(inputs[i]);
        validate_input(inputs[i], resolved.get(), i);
        const DepthMap& map = *resolved.get();
        if (!map.normals.empty()) {
            any_normals = true;
        } else {
            all_normals = false;
        }
        if (map.confidence.empty()) {
            all_confidence = false;
        }
        if (inputs[i].image == nullptr && !inputs[i].image_loader) {
            all_image = false;
        }
    }
    // A normal is only emitted when *every* contributing map supplies one;
    // likewise a meaningful summed confidence needs the container everywhere.
    const bool use_normals = any_normals && all_normals;
    // A repaired pixel is only ever produced on a FILTERED map, which always
    // carries a confidence buffer, so the weighted sum below (taken only when
    // every input has one) is where a repaired sample's low weight applies.
    // Colours need both the option and an image on *every* input: a voxel can be
    // fed by several maps, and a map with no image contributes nothing to its
    // colour. Emitting colours while some inputs are image-less would leave
    // those voxels black, so require an image everywhere.
    const bool coloured = options.colours && all_image;
    FusionPlan plan;
    plan.use_normals = use_normals;
    plan.all_confidence = all_confidence;
    plan.coloured = coloured;
    return plan;
}

PointCloud fuse_depth_maps(const std::vector<FusionInput>& inputs, const FusionOptions& options) {
    PointCloud cloud;

    // -- validate every input up front --------------------------------------
    const FusionPlan plan = plan_fusion(inputs, options);
    const bool use_normals = plan.use_normals;
    const bool all_confidence = plan.all_confidence;
    const bool coloured = plan.coloured;

    // -- choose the voxel size ----------------------------------------------
    double voxel = options.voxel_size;
    if (!(voxel > 0.0)) {
        voxel = auto_voxel_size(inputs, options.min_confidence);
    }
    if (!(voxel > 0.0)) {
        // No valid samples (or no usable footprint): nothing to merge.
        return cloud;
    }

    // -- back-project in ordered batches and merge each into the grid --------
    // Samples of every input coexisting would cost tens of GB on a large block,
    // so a batch of inputs is back-projected in parallel (each input writes only
    // its own buffer), merged into the grid serially in input order, and freed
    // before the next batch. Voxel accumulation order is therefore the input
    // order exactly as with a single batch, so the result does not depend on the
    // batch size or the thread count.
    std::unordered_map<VoxelKey, VoxelAccumulator, VoxelKeyHash> grid;
    std::size_t batch_size = 4;
#ifdef _OPENMP
    batch_size = static_cast<std::size_t>(std::max(1, omp_get_max_threads())) * 2U;
#endif
    if (options.max_batch_inputs > 0) {
        batch_size = options.max_batch_inputs;
    }
    for (std::size_t batch_begin = 0; batch_begin < inputs.size(); batch_begin += batch_size) {
        const std::size_t batch_end = std::min(inputs.size(), batch_begin + batch_size);
    std::vector<std::vector<Sample>> per_input(batch_end - batch_begin);
    // An exception must not leave an OpenMP region: the first one is parked here
    // and rethrown after the loop; later iterations then skip their work.
    std::exception_ptr failure;
    std::atomic<bool> failed{false};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
    for (std::int64_t input_index = static_cast<std::int64_t>(batch_begin);
         input_index < static_cast<std::int64_t>(batch_end); ++input_index) {
        const FusionInput& in = inputs[static_cast<std::size_t>(input_index)];
        if (failed.load()) {
            continue;
        }
        try {
        // Valid: every input was resolved and validated above.
        const InputMap resolved(in);
        const DepthMap& map = *resolved.get();
        // On-demand photo: lives only for this iteration.
        Image loaded;
        const Image* photo = in.image;
        if (coloured && photo == nullptr && in.image_loader) {
            loaded = in.image_loader();
            validate_image(loaded, map,
                           "stereo::fuse_depth_maps: input " + std::to_string(input_index) + ": ");
            photo = &loaded;
        }
        const bool want_colour = coloured && photo != nullptr;
        std::vector<Sample>& out = per_input[static_cast<std::size_t>(input_index) - batch_begin];
        out.reserve(static_cast<std::size_t>(
            std::count_if(map.depths.begin(), map.depths.end(),
                          [](float d) { return d > 0.0F; })));

        back_project_rows(in, map, photo, want_colour, use_normals, options.min_confidence,
                          0, map.height, out);
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(fusion_failure)
#endif
            {
                if (failure == nullptr) {
                    failure = std::current_exception();
                    failed.store(true);
                }
            }
        }
    }
    if (failure != nullptr) {
        std::rethrow_exception(failure);
    }

        for (const std::vector<Sample>& samples : per_input) {
            for (const Sample& s : samples) {
                const VoxelKey key{floor_div(s.position.x(), voxel),
                                   floor_div(s.position.y(), voxel),
                                   floor_div(s.position.z(), voxel)};
                accumulate(grid[key], s);
            }
        }
    }

    // -- deterministic output order: lexicographic by voxel key -------------
    std::vector<VoxelKey> keys;
    keys.reserve(grid.size());
    for (const auto& entry : grid) {
        keys.push_back(entry.first);
    }
    std::sort(keys.begin(), keys.end());

    cloud.points.reserve(keys.size());
    if (use_normals) {
        cloud.normals.reserve(keys.size());
    }
    if (coloured) {
        cloud.colours.reserve(keys.size() * 3);
    }
    cloud.confidence.reserve(keys.size());

    for (const VoxelKey& key : keys) {
        const VoxelAccumulator& acc = grid.at(key);
        const double inv = 1.0 / static_cast<double>(acc.count);
        cloud.points.push_back(acc.position_sum * inv);
        if (use_normals) {
            Eigen::Vector3f n = acc.normal_sum;
            const float norm = n.norm();
            if (norm > 1e-12F) {
                n /= norm;
            } else {
                n = Eigen::Vector3f::Zero();
            }
            cloud.normals.push_back(n);
        }
        if (coloured) {
            const double denom =
                acc.colour_count > 0 ? static_cast<double>(acc.colour_count) : 1.0;
            push_colour(cloud, acc.colour_sum[0] / denom);
            push_colour(cloud, acc.colour_sum[1] / denom);
            push_colour(cloud, acc.colour_sum[2] / denom);
        }
        // With no confidence anywhere every summed value is 0, so fall back to
        // the sample count as the support weight instead.
        const double conf = all_confidence ? acc.confidence_sum : static_cast<double>(acc.count);
        cloud.confidence.push_back(static_cast<float>(conf));
    }

    return cloud;
}

namespace {

/// Visit the bit pattern of every footprint auto_voxel_size() would collect. A
/// positive float's bit pattern orders like its value, so integer histograms of
/// the bits select exact order statistics without holding the footprints.
template <class Fn>
void for_each_footprint_bits(const std::vector<FusionInput>& inputs, float min_confidence,
                             Fn&& fn) {
    for (const FusionInput& in : inputs) {
        if (!(std::abs(in.calibration.f) > 1e-12)) {
            continue;
        }
        const InputMap resolved(in);
        const DepthMap& map = *resolved.get();
        const bool unfiltered = map.confidence.empty();
        for (std::size_t idx = 0; idx < map.depths.size(); ++idx) {
            const float depth = map.depths[idx];
            if (!(depth > 0.0F)) {
                continue;
            }
            if (!unfiltered && map.confidence[idx] < min_confidence) {
                continue;
            }
            const float footprint =
                static_cast<float>(static_cast<double>(depth) / in.calibration.f);
            if (footprint > 0.0F) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &footprint, sizeof bits);
                fn(bits);
            }
        }
    }
}

float float_from_bits(std::uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof value);
    return value;
}

/// auto_voxel_size() without the footprint vector: the same median, found with
/// two histogram passes over the depth buffers.
double auto_voxel_size_streaming(const std::vector<FusionInput>& inputs, float min_confidence) {
    std::vector<std::uint64_t> high(65536, 0);
    std::uint64_t total = 0;
    for_each_footprint_bits(inputs, min_confidence, [&](std::uint32_t bits) {
        ++high[bits >> 16U];
        ++total;
    });
    if (total == 0) {
        return 0.0;
    }
    const std::uint64_t mid = total / 2;
    // The element at rank `mid` is the upper median; an even count also needs the
    // one below it. Locate each rank's high bin and its offset within the bin.
    struct Target {
        std::uint64_t rank = 0;
        std::uint32_t bin = 0;
        std::uint64_t offset = 0;
        std::uint32_t bits = 0;
    };
    std::vector<Target> targets(total % 2 == 0 ? 2 : 1);
    targets.back().rank = mid;
    if (total % 2 == 0) {
        targets.front().rank = mid - 1;
    }
    for (Target& t : targets) {
        std::uint64_t before = 0;
        for (std::uint32_t b = 0; b < high.size(); ++b) {
            if (t.rank < before + high[b]) {
                t.bin = b;
                t.offset = t.rank - before;
                break;
            }
            before += high[b];
        }
    }
    // One pass over the low halves of the bins that hold a target.
    std::unordered_map<std::uint32_t, std::vector<std::uint64_t>> low;
    for (const Target& t : targets) {
        low.emplace(t.bin, std::vector<std::uint64_t>(65536, 0));
    }
    for_each_footprint_bits(inputs, min_confidence, [&](std::uint32_t bits) {
        const auto it = low.find(bits >> 16U);
        if (it != low.end()) {
            ++it->second[bits & 0xFFFFU];
        }
    });
    for (Target& t : targets) {
        const std::vector<std::uint64_t>& hist = low.at(t.bin);
        std::uint64_t before = 0;
        for (std::uint32_t b = 0; b < hist.size(); ++b) {
            if (t.offset < before + hist[b]) {
                t.bits = (t.bin << 16U) | b;
                break;
            }
            before += hist[b];
        }
    }
    const float hi = float_from_bits(targets.back().bits);
    if (total % 2 == 1) {
        return static_cast<double>(hi);
    }
    const float lo = float_from_bits(targets.front().bits);
    return 0.5 * (static_cast<double>(lo) + static_cast<double>(hi));
}

// One spooled sample: key (3 x i64), position (3 x f64), normal (3 x f32), colour
// (3 x f32), confidence (f32), has_colour (u32).
constexpr std::size_t kSpoolRecordBytes = 80;

void pack_sample(const Sample& s, const VoxelKey& key, std::uint8_t* rec) {
    const std::int64_t k[3] = {key.x, key.y, key.z};
    std::memcpy(rec, k, 24);
    const double p[3] = {s.position.x(), s.position.y(), s.position.z()};
    std::memcpy(rec + 24, p, 24);
    const float n[3] = {s.normal.x(), s.normal.y(), s.normal.z()};
    std::memcpy(rec + 48, n, 12);
    std::memcpy(rec + 60, s.colour, 12);
    std::memcpy(rec + 72, &s.confidence, 4);
    const std::uint32_t has = s.has_colour ? 1U : 0U;
    std::memcpy(rec + 76, &has, 4);
}

Sample unpack_sample(const std::uint8_t* rec) {
    Sample s;
    double p[3];
    std::memcpy(p, rec + 24, 24);
    s.position = Eigen::Vector3d(p[0], p[1], p[2]);
    float n[3];
    std::memcpy(n, rec + 48, 12);
    s.normal = Eigen::Vector3f(n[0], n[1], n[2]);
    std::memcpy(s.colour, rec + 60, 12);
    std::memcpy(&s.confidence, rec + 72, 4);
    std::uint32_t has = 0;
    std::memcpy(&has, rec + 76, 4);
    s.has_colour = has != 0;
    return s;
}

VoxelKey spool_key(const std::uint8_t* rec) {
    std::int64_t k[3];
    std::memcpy(k, rec, 24);
    return VoxelKey{k[0], k[1], k[2]};
}

}  // namespace

StoreFusionResult fuse_depth_maps_to_store(const std::vector<FusionInput>& inputs,
                                           const StoreFusionOptions& so) {
    namespace fs = std::filesystem;
    const FusionOptions& options = so.fusion;
    StoreFusionResult result;
    const std::uint64_t budget = so.budget_bytes == 0 ? (256ULL << 20U) : so.budget_bytes;

    const FusionPlan plan = plan_fusion(inputs, options);
    std::uint32_t attributes = 0;
    if (plan.use_normals) attributes |= cloud_attr::kNormals;
    if (plan.coloured) attributes |= cloud_attr::kColours;
    if (so.keep_confidence) attributes |= cloud_attr::kConfidence;

    double voxel = options.voxel_size;
    if (!(voxel > 0.0)) {
        voxel = auto_voxel_size_streaming(inputs, options.min_confidence);
    }
    result.voxel_size = voxel;

    PointCloudStore::Options store_options;
    store_options.attributes = attributes;
    store_options.order = PointCloudStore::Order::CellKey;
    store_options.cell_size = voxel > 0.0 ? voxel : 1.0;
    store_options.sorted_input = true;
    result.store = PointCloudStore::create(so.store_root, budget, store_options);
    if (!(voxel > 0.0)) {
        result.store->finalize();  // no valid samples: an empty store
        return result;
    }

    // -- back-project band by band into the sort -------------------------------
    const fs::path spool_dir = so.store_root / "spool";
    RecordSorter sorter(spool_dir, kSpoolRecordBytes, budget / 8);
    std::size_t threads = 1;
#ifdef _OPENMP
    threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#endif
    const std::size_t bands_per_batch = threads * 2U;
    // Samples one batch of bands may hold: a sixteenth of the budget.
    const std::uint64_t batch_samples =
        std::max<std::uint64_t>(16384ULL * bands_per_batch, (budget / 16) / sizeof(Sample));
    const std::size_t samples_per_band =
        static_cast<std::size_t>(std::max<std::uint64_t>(1, batch_samples / bands_per_batch));

    for (std::size_t input_index = 0; input_index < inputs.size(); ++input_index) {
        const FusionInput& in = inputs[input_index];
        const InputMap resolved(in);
        const DepthMap& map = *resolved.get();
        Image loaded;
        const Image* photo = in.image;
        if (plan.coloured && photo == nullptr && in.image_loader) {
            loaded = in.image_loader();
            validate_image(loaded, map,
                           "stereo::fuse_depth_maps: input " + std::to_string(input_index) + ": ");
            photo = &loaded;
        }
        const bool want_colour = plan.coloured && photo != nullptr;
        const int band_rows = static_cast<int>(std::max<std::size_t>(
            1, std::min<std::size_t>(static_cast<std::size_t>(map.height),
                                     samples_per_band / static_cast<std::size_t>(map.width))));
        for (int row0 = 0; row0 < map.height;) {
            // One batch: consecutive bands, back-projected in parallel and spooled
            // in band order, so the record order is the in-memory sample order.
            std::vector<std::pair<int, int>> bands;
            for (std::size_t b = 0; b < bands_per_batch && row0 < map.height; ++b) {
                const int row1 = std::min(map.height, row0 + band_rows);
                bands.emplace_back(row0, row1);
                row0 = row1;
            }
            std::vector<std::vector<Sample>> per_band(bands.size());
            std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)
#endif
            for (std::int64_t b = 0; b < static_cast<std::int64_t>(bands.size()); ++b) {
                try {
                    back_project_rows(in, map, photo, want_colour, plan.use_normals,
                                      options.min_confidence, bands[static_cast<std::size_t>(b)].first,
                                      bands[static_cast<std::size_t>(b)].second,
                                      per_band[static_cast<std::size_t>(b)]);
                } catch (...) {
#ifdef _OPENMP
#pragma omp critical(fusion_store_failure)
#endif
                    {
                        if (failure == nullptr) {
                            failure = std::current_exception();
                        }
                    }
                }
            }
            if (failure != nullptr) {
                std::rethrow_exception(failure);
            }
            std::uint8_t rec[kSpoolRecordBytes];
            for (const std::vector<Sample>& samples : per_band) {
                for (const Sample& s : samples) {
                    const VoxelKey key{floor_div(s.position.x(), voxel),
                                       floor_div(s.position.y(), voxel),
                                       floor_div(s.position.z(), voxel)};
                    pack_sample(s, key, rec);
                    sorter.add(rec);
                }
                result.samples += samples.size();
            }
        }
        if (so.on_progress) {
            so.on_progress(0.5 * static_cast<double>(input_index + 1) /
                           static_cast<double>(inputs.size()));
        }
    }
    result.spilled_runs = sorter.spilled_runs();

    // -- reduce each voxel, in sample order, into the store ----------------------
    std::unique_ptr<RecordSorter::Reader> reader = sorter.finish();
    PointCloud batch;
    std::vector<CloudCellKey> batch_keys;
    constexpr std::size_t kBatchPoints = 1U << 16U;
    const auto flush_batch = [&]() {
        if (!batch.points.empty()) {
            result.store->append(batch, batch_keys);
            batch = PointCloud();
            batch_keys.clear();
        }
    };
    VoxelAccumulator acc;
    VoxelKey current;
    bool open = false;
    const auto emit_voxel = [&]() {
        const double inv = 1.0 / static_cast<double>(acc.count);
        batch.points.push_back(acc.position_sum * inv);
        if (plan.use_normals) {
            Eigen::Vector3f n = acc.normal_sum;
            const float norm = n.norm();
            if (norm > 1e-12F) {
                n /= norm;
            } else {
                n = Eigen::Vector3f::Zero();
            }
            batch.normals.push_back(n);
        }
        if (plan.coloured) {
            const double denom =
                acc.colour_count > 0 ? static_cast<double>(acc.colour_count) : 1.0;
            push_colour(batch, acc.colour_sum[0] / denom);
            push_colour(batch, acc.colour_sum[1] / denom);
            push_colour(batch, acc.colour_sum[2] / denom);
        }
        const double conf =
            plan.all_confidence ? acc.confidence_sum : static_cast<double>(acc.count);
        batch.confidence.push_back(static_cast<float>(conf));
        batch_keys.push_back(CloudCellKey{current.x, current.y, current.z});
        if (batch.points.size() >= kBatchPoints) {
            flush_batch();
        }
    };
    std::uint8_t rec[kSpoolRecordBytes];
    std::uint64_t reduced = 0;
    while (reader->next(rec)) {
        const VoxelKey key = spool_key(rec);
        if (open && !(key == current)) {
            emit_voxel();
            acc = VoxelAccumulator();
        }
        current = key;
        open = true;
        accumulate(acc, unpack_sample(rec));
        if (so.on_progress && (++reduced & 0xFFFFFU) == 0 && result.samples > 0) {
            so.on_progress(0.5 + 0.5 * static_cast<double>(reduced) /
                                     static_cast<double>(result.samples));
        }
    }
    if (open) {
        emit_voxel();
    }
    flush_batch();
    result.store->finalize();
    // Close the run files before removing them (Windows refuses otherwise).
    reader.reset();
    std::error_code ec;
    fs::remove_all(spool_dir, ec);
    if (so.on_progress) {
        so.on_progress(1.0);
    }
    return result;
}

}  // namespace alphashape::stereo
