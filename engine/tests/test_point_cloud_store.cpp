// PointCloudStore and the out-of-core point cloud build.
//
// The store tests pin the on-disk record format, the chunked iteration, the
// external sort and the reopen path. The fusion tests pin that the out-of-core
// BuildPointCloud produces the same cloud as the in-memory fusion, that it
// exports and saves to the same bytes, and that a 5 million point fusion stays
// inside a 512 MiB budget.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/stereo/fusion.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/io/project_io.hpp"
#include "common/io/sidecars.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "model/camera/calibration.hpp"
#include "model/cloud/point_cloud_store.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A scratch directory removed on scope exit.
class TempDir {
public:
    TempDir() {
        dir_ = fs::path(platform::unique_temp_path("alphashape_cloud_store_", ""));
        std::error_code ec;
        fs::create_directories(dir_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    fs::path path(const std::string& name) const { return dir_ / name; }

private:
    fs::path dir_;
};

double to_mb(std::uint64_t bytes) { return static_cast<double>(bytes) / (1024.0 * 1024.0); }

/// A deterministic cloud carrying every attribute the store can hold.
PointCloud make_cloud(std::size_t n, std::uint64_t seed = 7) {
    std::uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    const auto next = [&state]() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 33U);
    };
    const auto unit = [&next]() { return static_cast<double>(next() % 100000U) / 100000.0; };
    PointCloud cloud;
    LasAttributes& las = cloud.las_attributes;
    for (std::size_t i = 0; i < n; ++i) {
        cloud.points.emplace_back(unit() * 20.0 - 10.0, unit() * 20.0 - 10.0, unit() * 4.0);
        cloud.normals.emplace_back(static_cast<float>(unit()), static_cast<float>(unit()),
                                   static_cast<float>(unit()));
        cloud.colours.push_back(static_cast<std::uint8_t>(next()));
        cloud.colours.push_back(static_cast<std::uint8_t>(next()));
        cloud.colours.push_back(static_cast<std::uint8_t>(next()));
        cloud.confidence.push_back(static_cast<float>(unit()));
        cloud.classes.push_back(static_cast<std::uint8_t>(next() % 20U));
        cloud.selected.push_back(static_cast<std::uint8_t>(next() % 2U));
        cloud.source_camera.push_back(static_cast<std::int32_t>(next() % 50U) - 1);
        las.intensity.push_back(static_cast<std::uint16_t>(next()));
        las.gps_time.push_back(1.0e6 + unit() * 1000.0);
        las.return_number.push_back(static_cast<std::uint8_t>(1U + next() % 5U));
        las.number_of_returns.push_back(static_cast<std::uint8_t>(5U));
        las.flags.push_back(static_cast<std::uint8_t>(next() % 64U));
        las.scanner_channel.push_back(static_cast<std::uint8_t>(next() % 4U));
        las.scan_angle.push_back(static_cast<float>(unit() * 60.0 - 30.0));
        las.user_data.push_back(static_cast<std::uint8_t>(next()));
        las.point_source_id.push_back(static_cast<std::uint16_t>(next()));
        las.nir.push_back(static_cast<std::uint16_t>(next()));
    }
    return cloud;
}

/// Points [b, e) of `c` as a cloud, every attribute sliced alike.
PointCloud slice(const PointCloud& c, std::size_t b, std::size_t e) {
    PointCloud out;
    const auto cut = [b, e](const auto& from, auto& to, std::size_t stride) {
        if (!from.empty()) {
            to.assign(from.begin() + static_cast<std::ptrdiff_t>(b * stride),
                      from.begin() + static_cast<std::ptrdiff_t>(e * stride));
        }
    };
    cut(c.points, out.points, 1);
    cut(c.normals, out.normals, 1);
    cut(c.colours, out.colours, 3);
    cut(c.confidence, out.confidence, 1);
    cut(c.classes, out.classes, 1);
    cut(c.selected, out.selected, 1);
    cut(c.source_camera, out.source_camera, 1);
    const LasAttributes& l = c.las_attributes;
    LasAttributes& o = out.las_attributes;
    cut(l.intensity, o.intensity, 1);
    cut(l.gps_time, o.gps_time, 1);
    cut(l.return_number, o.return_number, 1);
    cut(l.number_of_returns, o.number_of_returns, 1);
    cut(l.flags, o.flags, 1);
    cut(l.scanner_channel, o.scanner_channel, 1);
    cut(l.scan_angle, o.scan_angle, 1);
    cut(l.user_data, o.user_data, 1);
    cut(l.point_source_id, o.point_source_id, 1);
    cut(l.nir, o.nir, 1);
    return out;
}

/// `c` with its points reordered to `order`.
PointCloud permute(const PointCloud& c, const std::vector<std::size_t>& order) {
    PointCloud out;
    for (const std::size_t i : order) {
        const PointCloud one = slice(c, i, i + 1);
        const auto add = [](auto& to, const auto& from) { to.insert(to.end(), from.begin(), from.end()); };
        add(out.points, one.points);
        add(out.normals, one.normals);
        add(out.colours, one.colours);
        add(out.confidence, one.confidence);
        add(out.classes, one.classes);
        add(out.selected, one.selected);
        add(out.source_camera, one.source_camera);
        add(out.las_attributes.intensity, one.las_attributes.intensity);
        add(out.las_attributes.gps_time, one.las_attributes.gps_time);
        add(out.las_attributes.return_number, one.las_attributes.return_number);
        add(out.las_attributes.number_of_returns, one.las_attributes.number_of_returns);
        add(out.las_attributes.flags, one.las_attributes.flags);
        add(out.las_attributes.scanner_channel, one.las_attributes.scanner_channel);
        add(out.las_attributes.scan_angle, one.las_attributes.scan_angle);
        add(out.las_attributes.user_data, one.las_attributes.user_data);
        add(out.las_attributes.point_source_id, one.las_attributes.point_source_id);
        add(out.las_attributes.nir, one.las_attributes.nir);
    }
    return out;
}

std::vector<std::uint8_t> read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(in), {});
}

}  // namespace

// ---------------------------------------------------------------------------
// The store
// ---------------------------------------------------------------------------

TEST(PointCloudStore, RoundTrip) {
    TempDir dir;
    const PointCloud cloud = make_cloud(5000);
    const std::uint32_t attrs = cloud_attributes_of(cloud);
    ASSERT_EQ(attrs, cloud_attr::kAll) << "the fixture must carry every attribute";

    // Insertion order: every record comes back exactly, in the order appended.
    PointCloudStore::Options options;
    options.attributes = attrs;
    auto store = PointCloudStore::create(dir.path("insertion"), 1U << 20U, options);
    store->append(slice(cloud, 0, 1200));
    store->append(slice(cloud, 1200, 1201));
    store->append(slice(cloud, 1201, 5000));
    EXPECT_FALSE(store->finalised());
    store->finalize();
    EXPECT_TRUE(store->finalised());
    ASSERT_EQ(store->size(), 5000U);
    EXPECT_TRUE(store->read_all_bounded(1ULL << 30U) == cloud);
    EXPECT_TRUE(store->read_range(1190, 20) == slice(cloud, 1190, 1210));
    EXPECT_EQ(store->read_range(4990, 100).points.size(), 10U);
    EXPECT_TRUE(store->read_range(5000, 10).points.empty());

    // A part that lacks an attribute the store carries is refused.
    auto strict = PointCloudStore::create(dir.path("strict"), 1U << 20U, options);
    PointCloud missing = slice(cloud, 0, 10);
    missing.las_attributes.nir.clear();
    EXPECT_THROW(strict->append(missing), ValueError);

    // The store is the cloud: the store-backed PointCloud compares equal.
    const PointCloud backed = make_store_backed_cloud(store, nullptr);
    EXPECT_TRUE(backed.store_backed());
    EXPECT_EQ(backed.size(), 5000U);
    EXPECT_TRUE(backed.points.empty());
    EXPECT_TRUE(backed == cloud);

    // Cell-key order: the records come back sorted by key, ties in append order.
    PointCloudStore::Options keyed;
    keyed.attributes = attrs;
    keyed.order = PointCloudStore::Order::CellKey;
    keyed.cell_size = 2.5;
    auto sorted = PointCloudStore::create(dir.path("keyed"), 1U << 20U, keyed);
    sorted->append(slice(cloud, 0, 2500));
    sorted->append(slice(cloud, 2500, 5000));
    sorted->finalize();
    std::vector<std::size_t> expected(cloud.points.size());
    std::iota(expected.begin(), expected.end(), std::size_t{0});
    std::stable_sort(expected.begin(), expected.end(), [&](std::size_t a, std::size_t b) {
        return cloud_cell_key(cloud.points[a], 2.5) < cloud_cell_key(cloud.points[b], 2.5);
    });
    EXPECT_TRUE(sorted->read_all_bounded(1ULL << 30U) == permute(cloud, expected));

    // read_cell returns exactly the points of one cell.
    const CloudCellKey probe = cloud_cell_key(cloud.points[123], 2.5);
    std::size_t in_cell = 0;
    for (const Eigen::Vector3d& p : cloud.points) {
        in_cell += cloud_cell_key(p, 2.5) == probe ? 1U : 0U;
    }
    const PointCloud cell = sorted->read_cell(probe);
    EXPECT_EQ(cell.points.size(), in_cell);
    EXPECT_GT(in_cell, 0U);
    for (const Eigen::Vector3d& p : cell.points) {
        EXPECT_TRUE(cloud_cell_key(p, 2.5) == probe);
    }
    EXPECT_TRUE(sorted->read_cell(CloudCellKey{1000000, 0, 0}).points.empty());
    EXPECT_THROW(store->read_cell(probe), ValueError);

    // read_all_bounded refuses what would not fit.
    EXPECT_THROW(store->read_all_bounded(1000), BudgetError);
    EXPECT_NO_THROW(store->read_all_bounded(5000U * cloud_bytes_per_point(attrs)));
}

TEST(PointCloudStore, IteratesInChunks) {
    TempDir dir;
    const PointCloud cloud = make_cloud(10007);
    PointCloudStore::Options options;
    options.attributes = cloud_attributes_of(cloud);
    auto store = PointCloudStore::create(dir.path("s"), 1U << 20U, options);
    store->append(cloud);
    store->finalize();

    std::size_t chunks = 0;
    std::uint64_t expected_first = 0;
    PointCloud joined;
    store->foreach_chunk(1000, [&](const PointCloud& part, std::uint64_t first) {
        ++chunks;
        EXPECT_EQ(first, expected_first);
        EXPECT_GT(part.points.size(), 0U);
        EXPECT_LE(part.points.size(), 1000U);
        expected_first += part.points.size();
        joined.points.insert(joined.points.end(), part.points.begin(), part.points.end());
        joined.confidence.insert(joined.confidence.end(), part.confidence.begin(),
                                 part.confidence.end());
    });
    EXPECT_EQ(chunks, 11U);
    EXPECT_EQ(expected_first, 10007U);
    EXPECT_EQ(joined.points, cloud.points) << "every record exactly once, in order";
    EXPECT_EQ(joined.confidence, cloud.confidence);

    std::size_t singles = 0;
    store->foreach_chunk(1, [&](const PointCloud& part, std::uint64_t) {
        EXPECT_EQ(part.points.size(), 1U);
        ++singles;
    });
    EXPECT_EQ(singles, 10007U);
    EXPECT_THROW(store->foreach_chunk(0, [](const PointCloud&, std::uint64_t) {}), ValueError);

    // An empty store iterates nothing.
    auto empty = PointCloudStore::create(dir.path("empty"), 1U << 20U, options);
    empty->finalize();
    std::size_t visited = 0;
    empty->foreach_chunk(10, [&](const PointCloud&, std::uint64_t) { ++visited; });
    EXPECT_EQ(visited, 0U);
    EXPECT_EQ(empty->size(), 0U);
}

TEST(PointCloudStore, ReopenAfterWrite) {
    TempDir dir;
    const PointCloud cloud = make_cloud(3000);
    PointCloudStore::Options options;
    options.attributes = cloud_attributes_of(cloud);
    options.order = PointCloudStore::Order::CellKey;
    options.cell_size = 1.75;
    {
        auto store = PointCloudStore::create(dir.path("s"), 1U << 20U, options);
        store->append(cloud);
        store->finalize();
    }
    auto reopened = PointCloudStore::open(dir.path("s"), 1U << 20U);
    EXPECT_TRUE(reopened->finalised());
    EXPECT_EQ(reopened->size(), 3000U);
    EXPECT_EQ(reopened->attributes(), options.attributes);
    EXPECT_TRUE(reopened->order() == PointCloudStore::Order::CellKey);
    EXPECT_EQ(reopened->cell_size(), 1.75);
    const CloudCellKey probe = cloud_cell_key(cloud.points[5], 1.75);
    EXPECT_GT(reopened->read_cell(probe).points.size(), 0U);
    EXPECT_THROW(reopened->append(cloud), ValueError);

    // A store that was never finalised has no manifest and cannot be opened.
    auto unfinished = PointCloudStore::create(dir.path("unfinished"), 1U << 20U, options);
    unfinished->append(slice(cloud, 0, 10));
    EXPECT_THROW(PointCloudStore::open(dir.path("unfinished"), 1U << 20U), ProjectIOError);
    EXPECT_THROW(PointCloudStore::open(dir.path("absent"), 1U << 20U), ProjectIOError);

    // A records file that lost its tail disagrees with the manifest.
    const fs::path records = dir.path("s") / "records.aps";
    fs::resize_file(records, fs::file_size(records) - 5);
    EXPECT_THROW(PointCloudStore::open(dir.path("s"), 1U << 20U), ProjectIOError);
}

TEST(PointCloudStore, SortedInputSkipsTheSortAndChecksOrder) {
    TempDir dir;
    PointCloud cloud;
    for (int i = 0; i < 100; ++i) {
        cloud.points.emplace_back(static_cast<double>(i), 0.0, 0.0);
    }
    PointCloudStore::Options options;
    options.order = PointCloudStore::Order::CellKey;
    options.cell_size = 1.0;
    options.sorted_input = true;
    auto ok = PointCloudStore::create(dir.path("ok"), 1U << 20U, options);
    ok->append(cloud);
    ok->finalize();
    EXPECT_EQ(ok->size(), 100U);
    EXPECT_EQ(ok->read_cell(CloudCellKey{42, 0, 0}).points.size(), 1U);

    auto backwards = PointCloudStore::create(dir.path("bad"), 1U << 20U, options);
    std::reverse(cloud.points.begin(), cloud.points.end());
    EXPECT_THROW(backwards->append(cloud), ValueError);
}

TEST(PointCloudStore, SortsInSpilledRuns) {
    TempDir dir;
    // 40000 points of 96 bytes against a 1 MiB run: several spilled runs.
    PointCloud cloud = make_cloud(40000, 99);
    PointCloudStore::Options options;
    options.attributes = cloud_attributes_of(cloud);
    options.order = PointCloudStore::Order::CellKey;
    options.cell_size = 0.5;
    auto store = PointCloudStore::create(dir.path("s"), 1, options);
    store->append(cloud);
    store->finalize();
    ASSERT_EQ(store->size(), 40000U);
    std::vector<std::size_t> expected(cloud.points.size());
    std::iota(expected.begin(), expected.end(), std::size_t{0});
    std::stable_sort(expected.begin(), expected.end(), [&](std::size_t a, std::size_t b) {
        return cloud_cell_key(cloud.points[a], 0.5) < cloud_cell_key(cloud.points[b], 0.5);
    });
    EXPECT_TRUE(store->read_all_bounded(1ULL << 30U) == permute(cloud, expected));
    EXPECT_FALSE(fs::exists(dir.path("s") / "sort")) << "the sort directory must be removed";
}

TEST(RecordSorter, FoldsMoreRunsThanTheFanIn) {
    TempDir dir;
    // 32-byte records and the 1 MiB run floor give 32768 records per run; 66 runs
    // exceed the 64-way merge, so intermediate runs are merged first.
    constexpr std::size_t kRecord = 32;
    constexpr std::uint64_t kRecords = 66ULL * 32768ULL + 123ULL;
    RecordSorter sorter(dir.path("sort"), kRecord, 1);
    std::uint8_t record[kRecord] = {};
    std::uint64_t state = 12345;
    for (std::uint64_t seq = 0; seq < kRecords; ++seq) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::int64_t key[3] = {static_cast<std::int64_t>((state >> 40U) % 1000U) - 500, 7,
                                     -3};
        std::memcpy(record, key, 24);
        std::memcpy(record + 24, &seq, 8);
        sorter.add(record);
    }
    EXPECT_GE(sorter.spilled_runs(), 66U);
    auto reader = sorter.finish();
    std::uint64_t seen = 0;
    std::int64_t previous_key = -1000;
    std::uint64_t previous_seq = 0;
    while (reader->next(record)) {
        std::int64_t key[3];
        std::uint64_t seq = 0;
        std::memcpy(key, record, 24);
        std::memcpy(&seq, record + 24, 8);
        if (key[0] == previous_key) {
            ASSERT_GT(seq, previous_seq) << "equal keys must keep their append order";
        } else {
            ASSERT_GT(key[0], previous_key);
        }
        previous_key = key[0];
        previous_seq = seq;
        ++seen;
    }
    EXPECT_EQ(seen, kRecords);
    reader.reset();
    // Every run file is gone once the reader is.
    std::size_t leftover = 0;
    if (fs::exists(dir.path("sort"))) {
        for (const auto& entry : fs::directory_iterator(dir.path("sort"))) {
            (void)entry;
            ++leftover;
        }
    }
    EXPECT_EQ(leftover, 0U);
}

// ---------------------------------------------------------------------------
// Fusion into a store
// ---------------------------------------------------------------------------

namespace {

constexpr std::uint8_t kRepairedFlag = 1U;

Eigen::Matrix3d rotation(double ax, double ay, double az) {
    return (Eigen::AngleAxisd(az, Eigen::Vector3d::UnitZ()) *
            Eigen::AngleAxisd(ay, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(ax, Eigen::Vector3d::UnitX()))
        .toRotationMatrix();
}

/// The depth of the world plane z = 5 seen from the pose (R, t), one value per
/// pixel along the pixel's bearing. With `rich` the map also carries normals,
/// a confidence ramp with some zeros, and a repaired flag on some pixels, so
/// the fusion's weighting and filtering are exercised.
DepthMap plane_map(const Calibration& cal, const Eigen::Matrix3d& R, const Eigen::Vector3d& t,
                   std::int32_t camera_id, bool rich) {
    DepthMap map;
    map.camera_id = camera_id;
    map.width = cal.width;
    map.height = cal.height;
    map.downscale = 1;
    const std::size_t n = static_cast<std::size_t>(map.width) * static_cast<std::size_t>(map.height);
    map.depths.assign(n, -1.0F);
    if (rich) {
        map.normals.assign(n * 3, 0.0F);
        map.confidence.assign(n, 0.0F);
        map.flags.assign(n, 0);
    }
    const Eigen::Vector3d n_world(0.0, 0.0, 1.0);
    const Eigen::Vector3d n_cam = R * n_world;
    const double s_num = 5.0 + n_cam.dot(t);
    for (int j = 0; j < map.height; ++j) {
        for (int i = 0; i < map.width; ++i) {
            const std::size_t idx =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(map.width) +
                static_cast<std::size_t>(i);
            const Eigen::Vector3d ray = cal.unproject(
                Eigen::Vector2d(static_cast<double>(i) + 0.5, static_cast<double>(j) + 0.5));
            const double denom = n_cam.dot(ray);
            if (denom <= 1e-9) {
                continue;
            }
            const double s = s_num / denom;
            if (!(s > 0.0)) {
                continue;
            }
            // A few holes so the valid-pixel set is not a full rectangle.
            if (rich && (i * 7 + j * 13) % 29 == 0) {
                continue;
            }
            map.depths[idx] = static_cast<float>(s);
            if (rich) {
                const Eigen::Vector3d nn = -n_cam;
                map.normals[idx * 3 + 0] = static_cast<float>(nn.x());
                map.normals[idx * 3 + 1] = static_cast<float>(nn.y());
                map.normals[idx * 3 + 2] = static_cast<float>(nn.z());
                map.confidence[idx] =
                    (i + j) % 11 == 0 ? 0.0F : 0.2F + 0.8F * static_cast<float>((i * 3 + j) % 17) / 16.0F;
                if ((i + 2 * j) % 31 == 0) {
                    map.flags[idx] = kRepairedFlag;
                }
            }
        }
    }
    return map;
}

struct Pose {
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
};

std::vector<Pose> poses(int count) {
    std::vector<Pose> out;
    for (int k = 0; k < count; ++k) {
        const double a = 0.04 * static_cast<double>(k);
        out.push_back(Pose{rotation(-0.03 * static_cast<double>(k % 3), a, 0.01 * static_cast<double>(k)),
                           Eigen::Vector3d(0.12 * static_cast<double>(k), -0.05 * static_cast<double>(k % 2),
                                           0.02 * static_cast<double>(k))});
    }
    return out;
}

/// A document with one sensor, `count` cameras on a gentle arc, and an in-memory
/// depth-map set of plane maps. No photographs: point_colors stays off.
struct CloudScene {
    Document document;
    Chunk* chunk = nullptr;

    CloudScene(int count, int width, int height, bool rich, double focal = 0.0) {
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());
        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = width;
        sensor.height = height;
        sensor.calibration = Calibration::initial(CameraType::Frame, width, height,
                                                  focal > 0.0 ? focal : 1.2 * width);
        chunk->sensors().push_back(sensor);
        DepthMapsAsset& set = chunk->add_depth_maps("depth");
        const std::vector<Pose> ps = poses(count);
        for (int k = 0; k < count; ++k) {
            Camera camera;
            camera.id = chunk->allocate_id();
            camera.sensor_id = 0;
            camera.label = "cam" + std::to_string(k);
            camera.enabled = true;
            camera.pose.block<3, 3>(0, 0) = ps[static_cast<std::size_t>(k)].R;
            camera.pose.block<3, 1>(0, 3) = ps[static_cast<std::size_t>(k)].t;
            chunk->cameras().push_back(camera);
            set.data->push_back(
                plane_map(sensor.calibration, ps[static_cast<std::size_t>(k)].R,
                          ps[static_cast<std::size_t>(k)].t, camera.id, rich));
        }
    }

    Params cloud_params(const std::string& mode) {
        Params params = make_params(builtin_registry().require("BuildPointCloud"));
        params.set("point_colors", ParamValue{false});
        params.set("out_of_core", ParamValue{mode});
        return params;
    }

    const PointCloudAsset& build(const std::string& mode, double min_confidence = 0.0) {
        Params params = cloud_params(mode);
        params.set("min_confidence", ParamValue{min_confidence});
        run_task(builtin_registry(), document, "BuildPointCloud", params);
        return chunk->point_clouds().back();
    }
};

/// Scoped global budget.
class ScopedLimit {
public:
    explicit ScopedLimit(std::uint64_t bytes) : previous_(core::MemoryBudget::global().limit()) {
        core::MemoryBudget::set_global_limit(bytes);
    }
    ~ScopedLimit() { core::MemoryBudget::set_global_limit(previous_); }
    ScopedLimit(const ScopedLimit&) = delete;
    ScopedLimit& operator=(const ScopedLimit&) = delete;

private:
    std::uint64_t previous_;
};

double max_position_difference(const PointCloud& a, const PointCloud& b) {
    double worst = 0.0;
    const std::size_t n = std::min(a.points.size(), b.points.size());
    for (std::size_t i = 0; i < n; ++i) {
        worst = std::max(worst, (a.points[i] - b.points[i]).norm());
    }
    return worst;
}

}  // namespace

TEST(PointCloudStore, AutoKeepsSmallInMemory) {
    // The default out_of_core (auto) with a roomy budget keeps a small fixture in
    // memory, and its cloud equals an explicit out_of_core = off run.
    ScopedLimit limit(1ULL << 30U);
    CloudScene scene(4, 96, 72, true);
    Params defaults = make_params(builtin_registry().require("BuildPointCloud"));
    defaults.set("point_colors", ParamValue{false});
    EXPECT_EQ(defaults.get_string("out_of_core"), "auto");
    run_task(builtin_registry(), scene.document, "BuildPointCloud", defaults);
    const PointCloudAsset& automatic = scene.chunk->point_clouds().back();
    EXPECT_FALSE(automatic.data->store_backed()) << "auto must keep a small cloud in memory";
    ASSERT_GT(automatic.data->points.size(), 1000U);
    const PointCloud automatic_cloud = *automatic.data;

    const PointCloudAsset& off = scene.build("off");
    EXPECT_FALSE(off.data->store_backed());
    EXPECT_EQ(docxml::sidecar::encode_point_cloud(automatic_cloud),
              docxml::sidecar::encode_point_cloud(*off.data));
    std::cout << "[cloud-store] AutoKeepsSmallInMemory points " << automatic_cloud.points.size()
              << "\n";
}

TEST(PointCloudStore, AutoSelectsTheStoreWhenTheBudgetIsSmall) {
    ScopedLimit limit(4ULL << 20U);
    CloudScene scene(4, 96, 72, true);
    Params defaults = make_params(builtin_registry().require("BuildPointCloud"));
    defaults.set("point_colors", ParamValue{false});
    run_task(builtin_registry(), scene.document, "BuildPointCloud", defaults);
    EXPECT_TRUE(scene.chunk->point_clouds().back().data->store_backed());
    // uniform_sampling needs the whole cloud: auto steps aside, on refuses.
    Params sampled = make_params(builtin_registry().require("BuildPointCloud"));
    sampled.set("point_colors", ParamValue{false});
    sampled.set("uniform_sampling", ParamValue{true});
    run_task(builtin_registry(), scene.document, "BuildPointCloud", sampled);
    EXPECT_FALSE(scene.chunk->point_clouds().back().data->store_backed());
    sampled.set("out_of_core", ParamValue{std::string("on")});
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "BuildPointCloud", sampled),
                 ValueError);
}

TEST(PointCloudStore, MatchesInMemoryFusion) {
    ScopedLimit limit(1ULL << 30U);
    CloudScene scene(6, 160, 120, true);
    for (const double min_confidence : {0.0, 0.35}) {
        const PointCloud off = *scene.build("off", min_confidence).data;
        const PointCloudAsset& on_asset = scene.build("on", min_confidence);
        ASSERT_TRUE(on_asset.data->store_backed());
        ASSERT_GT(off.points.size(), 5000U);
        const double count_ratio =
            std::abs(static_cast<double>(on_asset.data->size()) - static_cast<double>(off.points.size())) /
            static_cast<double>(off.points.size());
        const PointCloud on = on_asset.data->materialise();
        std::cout << "[cloud-store] MatchesInMemoryFusion min_confidence " << min_confidence
                  << " points " << off.points.size() << " vs " << on.points.size()
                  << " count_ratio " << count_ratio << " max_position_diff "
                  << max_position_difference(off, on) << "\n";
        EXPECT_LE(count_ratio, 0.001);
        EXPECT_LE(max_position_difference(off, on), 1e-6);
        // The reduction repeats the in-memory arithmetic in the same order, so the
        // clouds are not just close: every attribute is equal.
        EXPECT_TRUE(on == off);
        EXPECT_FALSE(on.normals.empty());
        EXPECT_FALSE(on.confidence.empty());
    }
}

TEST(PointCloudStore, FusionIntoAStoreMatchesWithColoursAndSpills) {
    // The fusion call itself, with photographs, an automatic voxel size and a
    // budget small enough that the sample sort spills several runs.
    TempDir dir;
    const Calibration cal = Calibration::initial(CameraType::Frame, 192, 144, 230.0);
    const std::vector<Pose> ps = poses(5);
    std::vector<DepthMap> maps;
    maps.reserve(ps.size());
    std::vector<stereo::FusionInput> inputs;
    for (std::size_t k = 0; k < ps.size(); ++k) {
        maps.push_back(plane_map(cal, ps[k].R, ps[k].t, static_cast<std::int32_t>(k), true));
    }
    for (std::size_t k = 0; k < ps.size(); ++k) {
        stereo::FusionInput in;
        in.map = &maps[k];
        in.calibration = cal;
        in.R = ps[k].R;
        in.t = ps[k].t;
        in.image_loader = [k]() {
            Image image(192, 144, 3);
            const unsigned kk = static_cast<unsigned>(k);
            for (int y = 0; y < 144; ++y) {
                for (int x = 0; x < 192; ++x) {
                    const unsigned ux = static_cast<unsigned>(x);
                    const unsigned uy = static_cast<unsigned>(y);
                    image.at(x, y, 0) = static_cast<std::uint8_t>((ux * 5U + kk * 31U) % 256U);
                    image.at(x, y, 1) = static_cast<std::uint8_t>((uy * 3U + ux) % 256U);
                    image.at(x, y, 2) = static_cast<std::uint8_t>((ux + uy * 11U + kk * 7U) % 256U);
                }
            }
            return image;
        };
        inputs.push_back(in);
    }
    for (const double voxel : {0.0, 0.012}) {
        stereo::FusionOptions options;
        options.colours = true;
        options.min_confidence = 0.25F;
        options.voxel_size = voxel;
        const PointCloud memory = stereo::fuse_depth_maps(inputs, options);
        ASSERT_GT(memory.points.size(), 3000U);
        ASSERT_FALSE(memory.colours.empty());

        stereo::StoreFusionOptions store_options;
        store_options.fusion = options;
        store_options.store_root = dir.path("fused-" + std::to_string(voxel));
        store_options.budget_bytes = 1;  // runs of the 1 MiB floor
        const stereo::StoreFusionResult fused = stereo::fuse_depth_maps_to_store(inputs, store_options);
        ASSERT_NE(fused.store, nullptr);
        std::cout << "[cloud-store] fusion voxel " << voxel << " points " << memory.points.size()
                  << " vs " << fused.store->size() << " samples " << fused.samples
                  << " spilled_runs " << fused.spilled_runs << " resolved_voxel " << fused.voxel_size
                  << "\n";
        EXPECT_GT(fused.spilled_runs, 0U) << "the fixture must exercise the spill path";
        const PointCloud stored = fused.store->read_all_bounded(1ULL << 30U);
        EXPECT_EQ(stored.points.size(), memory.points.size());
        EXPECT_TRUE(stored == memory);
        EXPECT_FALSE(fs::exists(store_options.store_root / "spool"));
        // The finished store reopens.
        auto reopened = PointCloudStore::open(store_options.store_root, 1U << 20U);
        EXPECT_EQ(reopened->size(), memory.points.size());
    }
}

TEST(PointCloudStore, ExportAndSaveWork) {
    ScopedLimit limit(1ULL << 30U);
    TempDir dir;
    CloudScene scene(5, 128, 96, true);
    const PointCloud off = *scene.build("off").data;
    const PointCloudAsset& on_asset = scene.build("on");
    ASSERT_TRUE(on_asset.data->store_backed());
    ASSERT_GT(off.points.size(), 3000U);

    // PLY export streams from the store to the same bytes as the in-memory export.
    const auto export_to = [&](std::int32_t asset_id, const std::string& file,
                               const std::string& format) {
        Params params = make_params(builtin_registry().require("ExportPointCloud"));
        params.set("path", ParamValue{dir.path(file).string()});
        params.set("format", ParamValue{format});
        params.set("asset_id", ParamValue{static_cast<std::int64_t>(asset_id)});
        run_task(builtin_registry(), scene.document, "ExportPointCloud", params);
    };
    const std::int32_t off_id = scene.chunk->point_clouds()[scene.chunk->point_clouds().size() - 2].id;
    const std::int32_t on_id = on_asset.id;
    export_to(off_id, "off.ply", "ply");
    export_to(on_id, "on.ply", "ply");
    ASSERT_FALSE(read_file(dir.path("off.ply")).empty());
    EXPECT_EQ(read_file(dir.path("on.ply")), read_file(dir.path("off.ply")));

    // The store-backed asset is still a store afterwards: exporting did not
    // materialise it.
    EXPECT_TRUE(scene.chunk->point_clouds().back().data->store_backed());
    EXPECT_EQ(scene.chunk->point_clouds().back().data->materialised_cache, nullptr);

    // LAS needs a build with PROJ; where it is there the streamed file equals the
    // in-memory one.
    try {
        export_to(off_id, "off.las", "las");
        export_to(on_id, "on.las", "las");
        EXPECT_EQ(read_file(dir.path("on.las")), read_file(dir.path("off.las")));
    } catch (const Error& error) {
        ASSERT_NE(std::string(error.what()).find("PROJ"), std::string::npos) << error.what();
    }

    // The sidecar a save writes for the store is byte-identical to the in-memory
    // encoding of the same cloud.
    docxml::sidecar::write_point_cloud_file(*on_asset.data, dir.path("on.apc").string());
    EXPECT_EQ(read_file(dir.path("on.apc")), docxml::sidecar::encode_point_cloud(off));
    EXPECT_EQ(docxml::sidecar::encoded_point_cloud_size(*on_asset.data),
              docxml::sidecar::encoded_point_cloud_size(off));

    // A project holding the store-backed cloud saves, and reloads both ways.
    const std::string psx = dir.path("project.psx").string();
    ProjectIO::save(scene.document, psx);
    const std::uint64_t saved = ProjectIO::stream_threshold();
    for (const std::uint64_t threshold : {std::uint64_t{0}, std::uint64_t{1}}) {
        ProjectIO::set_stream_threshold(threshold);
        std::shared_ptr<Document> loaded = ProjectIO::load(psx);
        ProjectIO::set_stream_threshold(saved);
        ASSERT_EQ(loaded->workspace().chunks().size(), 1U);
        const Chunk& chunk = *loaded->workspace().chunks().front();
        ASSERT_GE(chunk.point_clouds().size(), 2U);
        for (const PointCloudAsset& slot : chunk.point_clouds()) {
            if (slot.id != off_id && slot.id != on_id) {
                continue;
            }
            EXPECT_EQ(slot.data->store_backed(), threshold == 1U)
                << "a cloud above the streaming threshold loads as a store";
            EXPECT_TRUE(*slot.data == off) << "asset " << slot.id << " threshold " << threshold;
        }
    }
}

TEST(PointCloudStore, ConsumersReadAStoreBackedCloud) {
    // A task that needs the vectors (here the statistics-bearing accessors) gets
    // the whole cloud through Chunk::point_cloud(): the const accessor caches a
    // materialisation, the mutable one converts the asset to memory.
    ScopedLimit limit(1ULL << 30U);
    CloudScene scene(3, 96, 72, true);
    const PointCloud off = *scene.build("off").data;
    scene.build("on");
    const Chunk& view = *scene.chunk;
    ASSERT_TRUE(view.point_clouds().back().data->store_backed());
    EXPECT_TRUE(view.point_cloud() == off);
    EXPECT_TRUE(view.point_clouds().back().data->store_backed()) << "a read must not convert";
    PointCloud& mutable_cloud = scene.chunk->point_cloud();
    EXPECT_FALSE(scene.chunk->point_clouds().back().data->store_backed());
    EXPECT_EQ(mutable_cloud.points.size(), off.points.size());
    EXPECT_TRUE(mutable_cloud == off);
}

// ---------------------------------------------------------------------------
// Heavy: 5 million points under a 512 MiB budget
// ---------------------------------------------------------------------------

TEST(PointCloudStore, MemoryBounded) {
    constexpr std::uint64_t kBudget = 512ULL << 20U;
    // The depth buffer is the one fixed cost the test carries into the baseline: a
    // 2800 x 2400 plane map is 6.7 million pixels and about one point per pixel.
    CloudScene scene(1, 2800, 2400, false);
    ScopedLimit limit(kBudget);
    int pinned_threads = 0;
#ifdef _OPENMP
    // The sample bands are OpenMP loops and every worker keeps allocator caches, so
    // the resident set depends on the worker count; pin it for a steady figure.
    omp_set_num_threads(2);
    pinned_threads = 2;
#endif
    std::cout << "[cloud-store] MemoryBounded threads " << pinned_threads << "\n";

    Params params = scene.cloud_params("auto");
    base::RssSampler sampler(std::chrono::milliseconds(25), 65536);
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    const auto start = std::chrono::steady_clock::now();
    run_task(builtin_registry(), scene.document, "BuildPointCloud", params);
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const std::uint64_t peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
    sampler.stop();

    const PointCloudAsset& asset = scene.chunk->point_clouds().back();
    ASSERT_TRUE(asset.data->store_backed()) << "auto must pick the store for 6.7 M pixels at 512 MiB";
    ASSERT_GE(asset.data->size(), 5000000U);
    const double growth_mb = to_mb(peak) - to_mb(baseline);
    std::cout << "[cloud-store] MemoryBounded points " << asset.data->size() << " seconds "
              << seconds << " baseline_mb " << to_mb(baseline) << " peak_mb " << to_mb(peak)
              << " growth_mb " << growth_mb << " store_mb "
              << to_mb(asset.data->store->disk_bytes()) << "\n";
    ::testing::Test::RecordProperty("seconds", static_cast<int>(seconds));

    // The store is the plane z = 5, in strictly increasing cell order, and
    // iterating it afterwards stays bounded too.
    std::uint64_t seen = 0;
    CloudCellKey previous{-1000000000, 0, 0};
    double worst_z = 0.0;
    asset.data->store->foreach_chunk(1U << 18U, [&](const PointCloud& part, std::uint64_t first) {
        const std::vector<CloudCellKey> keys =
            asset.data->store->read_keys(first, part.points.size());
        for (std::size_t i = 0; i < part.points.size(); ++i) {
            worst_z = std::max(worst_z, std::abs(part.points[i].z() - 5.0));
            EXPECT_TRUE(!(keys[i] < previous));
            previous = keys[i];
        }
        seen += part.points.size();
    });
    EXPECT_EQ(seen, asset.data->size());
    EXPECT_LT(worst_z, 1e-5);
    const std::uint64_t after_iteration =
        std::max(sampler.peak(), platform::current_resident_set_bytes());
    std::cout << "[cloud-store] MemoryBounded after_iteration_growth_mb "
              << to_mb(after_iteration) - to_mb(baseline) << "\n";
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LE(growth_mb, 512.0) << "resident set grew by " << growth_mb << " MB";
#endif
}

}  // namespace alphashape
