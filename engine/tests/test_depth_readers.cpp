// Depth-map consumers read through DepthMapReader.
//
// A small synthetic block (three nadir cameras over a rippled surface, maps
// larger than one 512-pixel tile so edge tiles exist) is run through every
// consumer twice: once with the maps in memory and once with the same maps in a
// DepthMapStore. The two must agree to the bit, and the in-memory result is
// pinned to a value computed by the code before the consumers were migrated.
// The heavy test saves and reloads a store of several hundred MiB and bounds
// the resident-set growth of each direction.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/io/zip.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/document.hpp"
#include "common/io/doc_xml.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

constexpr int kWidth = 560;   // wider and taller than one 512-pixel tile
constexpr int kHeight = 530;
constexpr int kCameras = 3;
constexpr std::uint64_t kMiB = std::uint64_t{1} << 20U;
// Above 2^53, so a manifest that loses precision shows up.
constexpr std::uint64_t kFingerprintBase = 0xFFFFFFFFFFFF0001U;

// Golden values: computed by the consumers on main, before they read through
// the reader. See the report of the change that introduced this file.
constexpr std::uint64_t kGoldenFusion = 0x385938804ebff60dULL;
constexpr std::uint64_t kGoldenDem = 0x344218474538051dULL;
constexpr std::uint64_t kGoldenProjectEntries = 0x801f0bd37de411c6ULL;

/// A scratch directory removed on scope exit.
class TempDir {
public:
    TempDir() {
        static int counter = 0;
        path_ = fs::temp_directory_path() /
                ("alphashape_depth_readers_" + std::to_string(platform::process_id()) + "_" +
                 std::to_string(counter++));
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

/// FNV-1a over raw bytes, chained: portable, unlike std::hash.
class Hasher {
public:
    void bytes(const void* data, std::size_t size) {
        const auto* p = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < size; ++i) {
            state_ = (state_ ^ p[i]) * 1099511628211ULL;
        }
    }
    template <class T>
    void vec(const std::vector<T>& v) {
        const std::uint64_t n = v.size();
        bytes(&n, sizeof(n));
        if (!v.empty()) {
            bytes(v.data(), v.size() * sizeof(T));
        }
    }
    void text(const std::string& s) {
        const std::uint64_t n = s.size();
        bytes(&n, sizeof(n));
        bytes(s.data(), s.size());
    }
    std::uint64_t value() const { return state_; }

private:
    std::uint64_t state_ = 14695981039346656037ULL;
};

std::uint64_t hash_cloud(const PointCloud& cloud) {
    Hasher h;
    h.vec(cloud.points);
    h.vec(cloud.normals);
    h.vec(cloud.colours);
    h.vec(cloud.confidence);
    return h.value();
}

std::uint64_t hash_elevation(const Elevation& dem) {
    Hasher h;
    h.vec(dem.raster.data);
    const int w = dem.raster.grid.width;
    const int hgt = dem.raster.grid.height;
    h.bytes(&w, sizeof(w));
    h.bytes(&hgt, sizeof(hgt));
    h.bytes(&dem.nodata, sizeof(dem.nodata));
    return h.value();
}

void report(const char* name, std::uint64_t value) {
    std::printf("[depthreaders] %s=0x%016llx\n", name, static_cast<unsigned long long>(value));
}

/// A nadir pinhole camera at (x, y, height): world to camera looks straight down.
void add_nadir_camera(Chunk& chunk, double x, double y, double height) {
    Camera camera;
    camera.id = static_cast<std::int32_t>(chunk.cameras().size());
    camera.sensor_id = 0;
    camera.enabled = true;
    Eigen::Matrix3d R = Eigen::Matrix3d::Zero();
    R(0, 0) = 1.0;
    R(1, 1) = -1.0;
    R(2, 2) = -1.0;
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3, 3>(0, 0) = R;
    pose.block<3, 1>(0, 3) = -R * Eigen::Vector3d(x, y, height);
    camera.pose = pose;
    chunk.cameras().push_back(camera);
}

/// The synthetic map of camera `id`: a rippled surface under a 100 m camera,
/// with holes, a confidence ramp, repaired pixels and camera-frame normals.
DepthMap make_map(const Calibration& cal, std::int32_t id) {
    DepthMap map;
    map.camera_id = id;
    map.width = kWidth;
    map.height = kHeight;
    map.downscale = 1;
    map.filter_mode = 1;
    map.alignment_fingerprint = kFingerprintBase + static_cast<std::uint64_t>(id);
    const std::size_t pixels = static_cast<std::size_t>(kWidth) * static_cast<std::size_t>(kHeight);
    map.depths.assign(pixels, -1.0F);
    map.normals.assign(pixels * 3U, 0.0F);
    map.confidence.assign(pixels, 0.0F);
    map.flags.assign(pixels, 0U);
    for (int j = 0; j < kHeight; ++j) {
        for (int i = 0; i < kWidth; ++i) {
            const std::size_t idx =
                static_cast<std::size_t>(j) * static_cast<std::size_t>(kWidth) +
                static_cast<std::size_t>(i);
            if ((i * 7 + j * 13 + id) % 19 == 0) {
                continue;  // a hole
            }
            const double height = 2.0 * std::sin(0.05 * i + id) + 1.5 * std::cos(0.07 * j);
            const Eigen::Vector3d ray =
                cal.unproject(Eigen::Vector2d(i + 0.5, j + 0.5));
            map.depths[idx] = static_cast<float>((100.0 - height) / std::abs(ray.z()));
            map.normals[idx * 3U + 2U] = -1.0F;
            map.confidence[idx] = static_cast<float>((i + j) % 10) / 10.0F;
            if (i % 17 == 0 && j % 3 == 0) {
                map.flags[idx] = kDepthRepairedFlag;
            }
        }
    }
    return map;
}

/// The block without any depth maps.
Document make_block_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.type = CameraType::Frame;
    sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, 560.0);
    chunk.sensors().push_back(sensor);
    add_nadir_camera(chunk, -8.0, 0.0, 100.0);
    add_nadir_camera(chunk, 0.0, 0.0, 100.0);
    add_nadir_camera(chunk, 8.0, 0.0, 100.0);
    return document;
}

std::vector<DepthMap> make_maps() {
    const Calibration cal = Calibration::initial(CameraType::Frame, kWidth, kHeight, 560.0);
    std::vector<DepthMap> maps;
    for (std::int32_t id = 0; id < kCameras; ++id) {
        maps.push_back(make_map(cal, id));
    }
    return maps;
}

/// The block with its maps in memory.
Document make_memory_document() {
    Document document = make_block_document();
    for (DepthMap& map : make_maps()) {
        document.active_chunk()->depth_maps().push_back(std::move(map));
    }
    return document;
}

/// Cut every map into 512-pixel tiles and write them into a new store at `root`.
DepthMapStore make_store(const fs::path& root, const std::vector<DepthMap>& maps) {
    std::vector<DepthMapInfo> infos = DepthMapReader::for_maps(maps)->maps();
    for (DepthMapInfo& info : infos) {
        info.revision = 1;
    }
    DepthMapStore store = DepthMapStore::create(root, infos);
    for (std::size_t m = 0; m < maps.size(); ++m) {
        const DepthMap& map = maps[m];
        const DepthMapInfo& info = infos[m];
        for (int ty = 0; ty < info.tile_rows; ++ty) {
            for (int tx = 0; tx < info.tile_cols; ++tx) {
                const int x0 = tx * info.tile_size;
                const int y0 = ty * info.tile_size;
                DepthTile tile;
                tile.width = std::min(info.tile_size, map.width - x0);
                tile.height = std::min(info.tile_size, map.height - y0);
                for (int ly = 0; ly < tile.height; ++ly) {
                    for (int lx = 0; lx < tile.width; ++lx) {
                        const std::size_t src =
                            static_cast<std::size_t>(y0 + ly) * static_cast<std::size_t>(map.width) +
                            static_cast<std::size_t>(x0 + lx);
                        tile.depth.push_back(map.depths[src]);
                        if (info.has_normals) {
                            tile.normals.push_back(map.normals[src * 3U + 0U]);
                            tile.normals.push_back(map.normals[src * 3U + 1U]);
                            tile.normals.push_back(map.normals[src * 3U + 2U]);
                        }
                        if (info.has_confidence) {
                            tile.confidence.push_back(map.confidence[src]);
                        }
                        if (info.has_flags) {
                            tile.flags.push_back(map.flags[src]);
                        }
                    }
                }
                store.write_tile(map.camera_id, tx, ty, tile);
            }
        }
    }
    return store;
}

/// The block with its maps in a store under `root` and none in memory.
Document make_store_document(const fs::path& root) {
    Document document = make_block_document();
    document.active_chunk()->set_depth_map_store(
        std::make_shared<const DepthMapStore>(make_store(root, make_maps())));
    return document;
}

PointCloud run_fusion(Document& document) {
    Params params = make_params(builtin_registry().require("BuildPointCloud"));
    params.set("point_colors", ParamValue{false});
    run_task(builtin_registry(), document, "BuildPointCloud", params);
    return document.active_chunk()->point_cloud();
}

const Elevation& run_dem(Document& document) {
    Params params = make_params(builtin_registry().require("BuildDem"));
    params.set("source_data", ParamValue{std::string("depth_maps")});
    params.set("interpolation", ParamValue{std::string("disabled")});
    params.set("resolution", ParamValue{0.5});
    params.set("fill_method", ParamValue{std::string("nearest")});
    params.set("smoothing", ParamValue{std::string("none")});
    run_task(builtin_registry(), document, "BuildDem", params);
    return document.active_chunk()->elevation();
}

/// Hash of every archive entry (name and uncompressed bytes), in name order.
std::uint64_t hash_entries(const Document& document) {
    ZipArchive archive;
    write_document(document, archive);
    std::vector<const ZipEntry*> entries;
    for (const ZipEntry& entry : archive.entries()) {
        entries.push_back(&entry);
    }
    std::sort(entries.begin(), entries.end(),
              [](const ZipEntry* a, const ZipEntry* b) { return a->name < b->name; });
    Hasher h;
    for (const ZipEntry* entry : entries) {
        h.text(entry->name);
        h.vec(entry->data);
    }
    return h.value();
}

// ---------------------------------------------------------------------------
// In-memory results are pinned to the pre-migration code.
// ---------------------------------------------------------------------------

TEST(DepthReaders, FusionInMemoryUnchanged) {
    Document document = make_memory_document();
    const PointCloud cloud = run_fusion(document);
    ASSERT_FALSE(cloud.points.empty());
    const std::uint64_t hash = hash_cloud(cloud);
    report("fusion", hash);
    EXPECT_EQ(hash, kGoldenFusion);
}

TEST(DepthReaders, DemInMemoryUnchanged) {
    Document document = make_memory_document();
    const Elevation& dem = run_dem(document);
    ASSERT_FALSE(dem.empty());
    const std::uint64_t hash = hash_elevation(dem);
    report("dem", hash);
    EXPECT_EQ(hash, kGoldenDem);
}

TEST(DepthReaders, OldProjectUnchanged) {
    // An in-memory project writes exactly the entries it wrote before the store
    // format changed: no store element, no store entries.
    Document document = make_memory_document();
    const std::uint64_t hash = hash_entries(document);
    report("project_entries", hash);
    EXPECT_EQ(hash, kGoldenProjectEntries);
}

// BEGIN-STORE-TESTS

// ---------------------------------------------------------------------------
// A store-backed set gives the same answers as the in-memory one.
// ---------------------------------------------------------------------------

TEST(DepthReaders, ReaderMapsMatchAcrossStorages) {
    TempDir dir;
    Document memory = make_memory_document();
    Document stored = make_store_document(dir.path() / "store");
    const std::unique_ptr<DepthMapReader> a = DepthMapReader::for_chunk(*memory.active_chunk());
    const std::unique_ptr<DepthMapReader> b = DepthMapReader::for_chunk(*stored.active_chunk());
    ASSERT_EQ(a->maps().size(), static_cast<std::size_t>(kCameras));
    ASSERT_EQ(b->maps().size(), static_cast<std::size_t>(kCameras));
    for (std::int32_t id = 0; id < kCameras; ++id) {
        EXPECT_NE(a->borrow_map(id), nullptr);
        EXPECT_EQ(b->borrow_map(id), nullptr);
        const MapView va(*a, id);
        const MapView vb(*b, id);
        EXPECT_EQ(va->width, vb->width);
        EXPECT_EQ(va->height, vb->height);
        EXPECT_EQ(va->downscale, vb->downscale);
        EXPECT_EQ(va->filter_mode, vb->filter_mode);
        EXPECT_EQ(va->alignment_fingerprint, vb->alignment_fingerprint);
        EXPECT_EQ(va->depths, vb->depths);
        EXPECT_EQ(va->normals, vb->normals);
        EXPECT_EQ(va->confidence, vb->confidence);
        EXPECT_EQ(va->flags, vb->flags);
    }
    EXPECT_THROW(b->read_map(99), ValueError);
    EXPECT_THROW(a->read_map(99), ValueError);
}

TEST(DepthReaders, FusionStoreMatchesMemory) {
    TempDir dir;
    Document memory = make_memory_document();
    Document stored = make_store_document(dir.path() / "store");
    const PointCloud a = run_fusion(memory);
    const PointCloud b = run_fusion(stored);
    ASSERT_FALSE(a.points.empty());
    EXPECT_EQ(hash_cloud(a), hash_cloud(b));
    EXPECT_TRUE(a == b);
}

TEST(DepthReaders, DemStoreMatchesMemory) {
    TempDir dir;
    Document memory = make_memory_document();
    Document stored = make_store_document(dir.path() / "store");
    const Elevation& a = run_dem(memory);
    const Elevation& b = run_dem(stored);
    ASSERT_FALSE(a.empty());
    EXPECT_EQ(hash_elevation(a), hash_elevation(b));
    EXPECT_EQ(a.raster.data, b.raster.data);
}

TEST(DepthReaders, NoDepthMapsThrows) {
    // A chunk with neither maps nor a store has nothing to fuse.
    Document document = make_block_document();
    EXPECT_THROW(run_fusion(document), ValueError);
}

// ---------------------------------------------------------------------------
// Save and load stream a store tile by tile.
// ---------------------------------------------------------------------------

/// True when every map of `a` and `b` is identical, read one map at a time.
void expect_same_maps(const Chunk& a, const Chunk& b) {
    const std::unique_ptr<DepthMapReader> ra = DepthMapReader::for_chunk(a);
    const std::unique_ptr<DepthMapReader> rb = DepthMapReader::for_chunk(b);
    ASSERT_EQ(ra->maps().size(), rb->maps().size());
    for (const DepthMapInfo& info : ra->maps()) {
        const DepthMapInfo* other = rb->info(info.camera_id);
        ASSERT_NE(other, nullptr);
        EXPECT_EQ(info.width, other->width);
        EXPECT_EQ(info.height, other->height);
        EXPECT_EQ(info.has_normals, other->has_normals);
        EXPECT_EQ(info.has_confidence, other->has_confidence);
        EXPECT_EQ(info.has_flags, other->has_flags);
        EXPECT_EQ(info.filter_mode, other->filter_mode);
        EXPECT_EQ(info.alignment_fingerprint, other->alignment_fingerprint);
        const MapView ma(*ra, info.camera_id);
        const MapView mb(*rb, info.camera_id);
        EXPECT_EQ(ma->depths, mb->depths);
        EXPECT_EQ(ma->normals, mb->normals);
        EXPECT_EQ(ma->confidence, mb->confidence);
        EXPECT_EQ(ma->flags, mb->flags);
    }
}

TEST(DepthReaders, StoreProjectRoundTrip) {
    TempDir dir;
    Document stored = make_store_document(dir.path() / "store");
    const std::string psx = (dir.path() / "stored.psx").string();
    ProjectIO::save(stored, psx);

    const std::shared_ptr<Document> loaded = ProjectIO::load(psx);
    ASSERT_NE(loaded, nullptr);
    const Chunk& chunk = *loaded->workspace().chunks().front();
    ASSERT_NE(chunk.depth_map_store(), nullptr);
    expect_same_maps(*stored.active_chunk(), chunk);

    // A consumer run on the reloaded project gives the original answer.
    Document original = make_memory_document();
    const PointCloud expected = run_fusion(original);
    Document reloaded_copy = make_block_document();
    reloaded_copy.active_chunk()->set_depth_map_store(chunk.depth_map_store());
    EXPECT_TRUE(run_fusion(reloaded_copy) == expected);
}

TEST(DepthReaders, StoreProjectWritesOneEntryPerTile) {
    TempDir dir;
    Document stored = make_store_document(dir.path() / "store");
    ZipArchive archive;
    write_document(stored, archive);
    const std::string prefix = "chunks/" + std::to_string(stored.active_chunk()->id()) +
                               "/depth_maps/store/";
    EXPECT_TRUE(archive.contains(prefix + "depth_maps.json"));
    // 560x530 with 512-pixel tiles is 2x2 tiles per camera.
    for (int cam = 0; cam < kCameras; ++cam) {
        for (int ty = 0; ty < 2; ++ty) {
            for (int tx = 0; tx < 2; ++tx) {
                EXPECT_TRUE(archive.contains(prefix + std::to_string(cam) + "/" +
                                             std::to_string(ty) + "_" + std::to_string(tx) +
                                             ".dmt"));
            }
        }
    }
    EXPECT_FALSE(archive.contains("chunks/" + std::to_string(stored.active_chunk()->id()) +
                                  "/depth_maps/store.bin"));
}

// ---------------------------------------------------------------------------
// Heavy lane: a store of several hundred MiB saves and loads in bounded memory.
// ---------------------------------------------------------------------------

namespace {

constexpr int kBigSide = 2048;
constexpr int kBigMaps = 5;
constexpr std::uint64_t kRssBudget = 96 * kMiB;

/// Deterministic, nearly incompressible tile content (a 32-bit LCG per sample),
/// so the tile files really are hundreds of MiB.
DepthTile big_tile(int camera, int tx, int ty, int w, int h) {
    DepthTile tile;
    tile.width = w;
    tile.height = h;
    const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    tile.depth.resize(pixels);
    tile.normals.resize(pixels * 3U);
    tile.confidence.resize(pixels);
    std::uint32_t state = static_cast<std::uint32_t>(camera * 7919 + ty * 131 + tx * 17 + 1);
    const auto next = [&state]() {
        state = state * 1664525U + 1013904223U;
        return static_cast<float>(state >> 8U) / static_cast<float>(1U << 24U);
    };
    for (std::size_t i = 0; i < pixels; ++i) {
        tile.depth[i] = 50.0F + 50.0F * next();
        tile.normals[i * 3U + 0U] = next();
        tile.normals[i * 3U + 1U] = next();
        tile.normals[i * 3U + 2U] = next();
        tile.confidence[i] = next();
    }
    return tile;
}

std::uint64_t directory_bytes(const fs::path& root) {
    std::uint64_t total = 0;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (entry.is_regular_file(ec)) {
            total += static_cast<std::uint64_t>(entry.file_size(ec));
        }
    }
    return total;
}

}  // namespace

TEST(DepthReaders, StoreSaveLoadStreams) {
    if (platform::current_resident_set_bytes() == 0) {
        GTEST_SKIP() << "platform cannot report RSS";
    }
    TempDir dir;
    std::vector<DepthMapInfo> infos;
    for (std::int32_t cam = 0; cam < kBigMaps; ++cam) {
        DepthMapInfo info;
        info.camera_id = cam;
        info.width = kBigSide;
        info.height = kBigSide;
        info.downscale = 1;
        info.tile_size = 512;
        info.tile_cols = (kBigSide + 511) / 512;
        info.tile_rows = (kBigSide + 511) / 512;
        info.has_normals = true;
        info.has_confidence = true;
        info.revision = 1;
        infos.push_back(info);
    }
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    {
        DepthMapStore store = DepthMapStore::create(dir.path() / "store", infos);
        for (const DepthMapInfo& info : infos) {
            for (int ty = 0; ty < info.tile_rows; ++ty) {
                for (int tx = 0; tx < info.tile_cols; ++tx) {
                    store.write_tile(info.camera_id, tx, ty,
                                     big_tile(info.camera_id, tx, ty, 512, 512));
                }
            }
        }
        chunk.set_depth_map_store(std::make_shared<const DepthMapStore>(std::move(store)));
    }
    const std::uint64_t store_bytes = directory_bytes(dir.path() / "store");
    std::cout << "[depthreaders] store_mib=" << store_bytes / kMiB << std::endl;
    ASSERT_GT(store_bytes, 300 * kMiB);

    const std::string psx = (dir.path() / "big.psx").string();
    std::uint64_t save_growth = 0;
    {
        const std::uint64_t baseline = platform::current_resident_set_bytes();
        base::RssSampler sampler(std::chrono::milliseconds(10), 8192);
        ProjectIO::save(document, psx);
        sampler.stop();
        save_growth = sampler.peak() > baseline ? sampler.peak() - baseline : 0;
    }
    std::cout << "[depthreaders] save_rss_growth_mib=" << save_growth / kMiB << std::endl;
    EXPECT_LE(save_growth, kRssBudget);

    std::shared_ptr<Document> loaded;
    std::uint64_t load_growth = 0;
    {
        const std::uint64_t baseline = platform::current_resident_set_bytes();
        base::RssSampler sampler(std::chrono::milliseconds(10), 8192);
        loaded = ProjectIO::load(psx);
        sampler.stop();
        load_growth = sampler.peak() > baseline ? sampler.peak() - baseline : 0;
    }
    std::cout << "[depthreaders] load_rss_growth_mib=" << load_growth / kMiB << std::endl;
    EXPECT_LE(load_growth, kRssBudget);

    ASSERT_NE(loaded, nullptr);
    const DepthMapStore* got = loaded->workspace().chunks().front()->depth_map_store().get();
    ASSERT_NE(got, nullptr);
    ASSERT_EQ(got->maps().size(), static_cast<std::size_t>(kBigMaps));
    for (const DepthMapInfo& info : infos) {
        for (int ty = 0; ty < info.tile_rows; ++ty) {
            for (int tx = 0; tx < info.tile_cols; ++tx) {
                const DepthTile expected = big_tile(info.camera_id, tx, ty, 512, 512);
                DepthTile tile;
                ASSERT_TRUE(got->read_tile(info.camera_id, tx, ty, tile));
                ASSERT_EQ(tile.depth, expected.depth);
                ASSERT_EQ(tile.normals, expected.normals);
                ASSERT_EQ(tile.confidence, expected.confidence);
            }
        }
    }
}

// END-STORE-TESTS

}  // namespace
}  // namespace alphashape
