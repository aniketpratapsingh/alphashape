// test_project_lazy_load.cpp -- opening and re-saving a project without
// decoding what nobody asked for.
//
// A project opened from disk leaves its heavy payloads (tie points, depth maps,
// dense clouds, meshes, DEMs, orthomosaics) in the archive. These tests count
// the payloads that get decoded (LazyAsset::payloads_loaded) and the ones a
// save copies without decoding (LazyAsset::payloads_carried):
//
//   * opening a project and running a read-only operation decodes nothing and
//     leaves the file untouched;
//   * touching one component decodes only that component's payloads, and a save
//     copies every other payload's stored bytes into the new archive;
//   * after such a save the document still loads its remaining payloads, and the
//     saved project reads back identical component for component.
//
// Every payload is synthetic.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/io/zip.hpp"
#include "base/platform/process.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/core/chunk.hpp"
#include "common/core/depth_map_store.hpp"
#include "common/core/document.hpp"
#include "common/core/lazy_asset.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/registry.hpp"
#include "common/tasks/task.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

struct TempDir {
    TempDir() : path(platform::unique_temp_path("alphashape_lazy_load_", "")) {
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    fs::path path;
};

std::vector<std::uint8_t> file_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
}

/// The archive a project at `project` keeps its content in.
fs::path archive_of(const fs::path& project) {
    if (project.extension() == ".psz") {
        return project;
    }
    fs::path base = project;
    base.replace_extension();
    return fs::path(base.string() + ".files") / "project.zip";
}

class ScopedLazyLoad;

class LazyLoad : public ::testing::Test {
protected:
    // Lazy loading is opt-in for library callers; these tests opt in.
    void SetUp() override {
        previous_ = ProjectIO::lazy_load();
        ProjectIO::set_lazy_load(true);
    }
    void TearDown() override { ProjectIO::set_lazy_load(previous_); }

private:
    bool previous_ = false;
};

class ScopedLazyLoad {
public:
    explicit ScopedLazyLoad(bool enabled) : previous_(ProjectIO::lazy_load()) {
        ProjectIO::set_lazy_load(enabled);
    }
    ~ScopedLazyLoad() { ProjectIO::set_lazy_load(previous_); }
    ScopedLazyLoad(const ScopedLazyLoad&) = delete;
    ScopedLazyLoad& operator=(const ScopedLazyLoad&) = delete;

private:
    bool previous_;
};

Keypoint make_keypoint(float x, float y) {
    Keypoint kp;
    kp.x = x;
    kp.y = y;
    kp.scale = 1.5F;
    kp.orientation = 0.25F;
    return kp;
}

Descriptor make_descriptor(std::uint8_t seed) {
    Descriptor d;
    for (std::size_t i = 0; i < Descriptor::kBytes; ++i) {
        d.bytes[i] = static_cast<std::uint8_t>(seed + i * 3U);
    }
    return d;
}

Image make_texture(int width, int height, int salt) {
    Image image(width, height, 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            image.at(x, y, 0) = static_cast<std::uint8_t>((x + y + salt) % 256);
            image.at(x, y, 1) = static_cast<std::uint8_t>((x * 3 + salt) % 256);
            image.at(x, y, 2) = static_cast<std::uint8_t>((y * 5 + salt) % 256);
        }
    }
    return image;
}

Elevation make_elevation(float base) {
    Elevation dem;
    dem.raster.grid.width = 2;
    dem.raster.grid.height = 2;
    dem.raster.grid.origin_x = 500000.0;
    dem.raster.grid.origin_y = 5410000.0;
    dem.raster.grid.pixel_size_x = 0.5;
    dem.raster.grid.pixel_size_y = 0.5;
    dem.raster.channels = 1;
    dem.raster.data = {base, base + 1.0F, base + 2.0F, base + 3.0F};
    dem.set_epsg(32633);
    dem.nodata = -9999.0F;
    dem.source = "depth_maps";
    dem.interpolation = "enabled";
    dem.support = {1U, 0U, 1U, 1U};
    return dem;
}

Orthomosaic make_ortho(std::uint8_t salt) {
    Orthomosaic ortho;
    ortho.raster.grid.width = 2;
    ortho.raster.grid.height = 2;
    ortho.raster.grid.origin_x = 500000.0;
    ortho.raster.grid.origin_y = 5410000.0;
    ortho.raster.grid.pixel_size_x = 0.5;
    ortho.raster.grid.pixel_size_y = 0.5;
    ortho.raster.channels = 4;
    ortho.raster.data.resize(16);
    for (std::size_t i = 0; i < ortho.raster.data.size(); ++i) {
        ortho.raster.data[i] = static_cast<std::uint8_t>((i * 7U + salt) % 256U);
    }
    ortho.set_epsg(32633);
    ortho.surface = "elevation";
    ortho.labels = RunLengthLabels::from_dense(2, 2, {0, 1, 1, -1});
    return ortho;
}

Mesh make_mesh(double offset, int salt) {
    Mesh mesh;
    mesh.vertices = {Eigen::Vector3d(offset, 0.0, 0.0), Eigen::Vector3d(1.0 + offset, 0.0, 0.0),
                     Eigen::Vector3d(0.0, 1.0, offset)};
    mesh.faces = {Eigen::Vector3i(0, 1, 2)};
    const std::uint8_t s = static_cast<std::uint8_t>(salt);
    mesh.colours = {s, s, s, s, s, s, s, s, s};
    return mesh;
}

// Payload counts of the fixture, per kind.
constexpr std::uint64_t kClouds = 2;
constexpr std::uint64_t kModels = 2;
constexpr std::uint64_t kDepthSets = 2;
constexpr std::uint64_t kElevations = 2;
constexpr std::uint64_t kOrthos = 2;
constexpr std::uint64_t kTiePointContainers = 1;
constexpr std::uint64_t kHeavyPayloads =
    kClouds + kModels + kDepthSets + kElevations + kOrthos + kTiePointContainers;

/// One chunk holding two of every heavy payload kind plus tie points.
Document build_document() {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("lazy");
    document.set_active_chunk_id(chunk.id());

    Sensor sensor;
    sensor.label = "sensor";
    sensor.type = CameraType::Frame;
    sensor.width = 64;
    sensor.height = 48;
    sensor.pixel_size_um = 3.0;
    sensor.focal_length_mm = 20.0;
    sensor.calibration = Calibration::initial(CameraType::Frame, 64, 48, 60.0);
    chunk.sensors().push_back(sensor);
    for (std::int32_t id = 0; id < 2; ++id) {
        Camera camera;
        camera.id = id;
        camera.sensor_id = 0;
        camera.label = "cam" + std::to_string(id);
        camera.enabled = true;
        camera.pose(0, 3) = static_cast<double>(id) + 0.5;
        chunk.cameras().push_back(camera);
    }

    for (std::int32_t camera_id = 0; camera_id < 2; ++camera_id) {
        KeypointSet set;
        set.camera_id = camera_id;
        set.keypoints = {make_keypoint(1.0F + static_cast<float>(camera_id), 2.0F),
                         make_keypoint(3.0F, 4.0F)};
        set.descriptors = {make_descriptor(static_cast<std::uint8_t>(camera_id)),
                           make_descriptor(static_cast<std::uint8_t>(camera_id + 9))};
        chunk.tie_points().keypoint_sets.push_back(set);
    }
    PairMatches pair;
    pair.camera_a = 0;
    pair.camera_b = 1;
    pair.matches = {KeypointMatch{0, 0}, KeypointMatch{1, 1}};
    chunk.tie_points().matches.push_back(pair);
    Track track;
    track.observations = {Observation{0, 0}, Observation{1, 0}};
    track.point = Eigen::Vector3d(1.5, -2.5, 3.5);
    chunk.tie_points().tracks.push_back(track);

    for (int i = 0; i < static_cast<int>(kClouds); ++i) {
        PointCloudAsset& asset = chunk.add_point_cloud("cloud " + std::to_string(i));
        asset.data->points = {Eigen::Vector3d(i, 0.0, 0.0), Eigen::Vector3d(0.0, i, 1.0)};
        asset.data->colours = {1, 2, 3, 4, 5, 6};
    }
    for (int i = 0; i < static_cast<int>(kModels); ++i) {
        ModelAsset& asset = chunk.add_model("model " + std::to_string(i));
        *asset.data = make_mesh(static_cast<double>(i), i * 20);
        asset.textures.push_back(make_texture(3, 2, i * 11));
        asset.source_id = 100 + i;
    }
    for (int i = 0; i < static_cast<int>(kDepthSets); ++i) {
        DepthMapsAsset& asset = chunk.add_depth_maps("depth " + std::to_string(i));
        DepthMap map;
        map.camera_id = i;
        map.width = 2;
        map.height = 1;
        map.downscale = 1;
        map.depths = {1.0F + static_cast<float>(i), -1.0F};
        asset.data->push_back(map);
    }
    for (int i = 0; i < static_cast<int>(kElevations); ++i) {
        ElevationAsset& asset = chunk.add_elevation("dem " + std::to_string(i));
        *asset.data = make_elevation(10.0F * static_cast<float>(i));
    }
    for (int i = 0; i < static_cast<int>(kOrthos); ++i) {
        OrthomosaicAsset& asset = chunk.add_orthomosaic("ortho " + std::to_string(i));
        *asset.data = make_ortho(static_cast<std::uint8_t>(i * 31));
    }
    return document;
}

/// True when every heavy payload of `chunk` is still in the archive.
bool all_pending(const Chunk& chunk) {
    const auto pending = [](const auto& slots) {
        return std::all_of(slots.begin(), slots.end(),
                           [](const auto& slot) { return slot.pending(); });
    };
    return chunk.tie_points_pending() && pending(chunk.point_clouds_unloaded()) &&
           pending(chunk.models_unloaded()) && pending(chunk.depth_map_sets_unloaded()) &&
           pending(chunk.elevations_unloaded()) && pending(chunk.orthomosaics_unloaded());
}

/// A task that only looks at the document.
class ReadOnlyProbeTask : public AbstractTask {
public:
    std::string name() const override { return "ReadOnlyProbe"; }
    bool read_only() const override { return true; }
    void declare_params(Params&) const override {}
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document& document, Params&, const Progress&) override {
        cameras_seen = document.active_chunk()->cameras().size();
    }
    std::size_t cameras_seen = 0;
};

class ModifyingProbeTask : public AbstractTask {
public:
    std::string name() const override { return "ModifyingProbe"; }
    void declare_params(Params&) const override {}
    TargetType target_type() const override { return TargetType::Chunk; }
    void apply(Document& document, Params&, const Progress&) override {
        document.active_chunk()->set_label("renamed");
    }
};

}  // namespace

TEST_F(LazyLoad, OpenAndReadOnlyCommandDecodeNothing) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    ProjectIO::save(build_document(), project.string());
    const std::vector<std::uint8_t> manifest_before = file_bytes(project);
    const std::vector<std::uint8_t> archive_before = file_bytes(archive_of(project));
    const auto mtime_before = fs::last_write_time(archive_of(project));

    LazyAsset::reset_payloads_loaded();
    LazyAsset::reset_payloads_carried();
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    Chunk& chunk = *loaded->active_chunk();
    ASSERT_TRUE(all_pending(chunk));
    EXPECT_EQ(chunk.label(), "lazy");
    EXPECT_EQ(chunk.cameras().size(), 2U);
    EXPECT_EQ(chunk.point_clouds_unloaded().size(), kClouds);
    EXPECT_EQ(chunk.models_unloaded().front().source_id, 100);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 0U);

    // A read-only task runs through the same path the CLI uses.
    TaskRegistry registry;
    auto probe = std::make_shared<ReadOnlyProbeTask>();
    registry.register_task(probe);
    registry.register_task(std::make_shared<ModifyingProbeTask>());
    Params read_params = make_params(registry.require("ReadOnlyProbe"));
    const std::uint64_t revision = loaded->revision();
    run_task(registry, *loaded, "ReadOnlyProbe", read_params);
    EXPECT_EQ(probe->cameras_seen, 2U);
    EXPECT_EQ(loaded->revision(), revision) << "a read-only task must not mark the document modified";
    EXPECT_EQ(LazyAsset::payloads_loaded(), 0U);
    EXPECT_TRUE(all_pending(chunk));

    // A task that modifies does move the revision.
    Params write_params = make_params(registry.require("ModifyingProbe"));
    run_task(registry, *loaded, "ModifyingProbe", write_params);
    EXPECT_NE(loaded->revision(), revision);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 0U);

    // Nothing above wrote the project.
    EXPECT_EQ(file_bytes(project), manifest_before);
    EXPECT_EQ(file_bytes(archive_of(project)), archive_before);
    EXPECT_EQ(fs::last_write_time(archive_of(project)), mtime_before);
}

TEST_F(LazyLoad, FirstAccessDecodesOnlyThatKind) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    const Document original = build_document();
    ProjectIO::save(original, project.string());

    LazyAsset::reset_payloads_loaded();
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    Chunk& chunk = *loaded->active_chunk();
    const Chunk& expected = *original.workspace().chunks().front();

    EXPECT_EQ(chunk.point_clouds().size(), kClouds);
    EXPECT_EQ(LazyAsset::payloads_loaded(), kClouds);
    EXPECT_TRUE(chunk.point_clouds() == expected.point_clouds());
    // A second access costs nothing.
    (void)chunk.point_clouds();
    EXPECT_EQ(LazyAsset::payloads_loaded(), kClouds);

    EXPECT_EQ(chunk.tie_points().keypoint_sets.size(), 2U);
    EXPECT_EQ(LazyAsset::payloads_loaded(), kClouds + kTiePointContainers);
    EXPECT_TRUE(chunk.tie_points() == expected.tie_points());
    EXPECT_TRUE(chunk.models_unloaded().front().pending());

    // The whole chunk equals the one that was saved.
    EXPECT_TRUE(chunk == expected);
    EXPECT_EQ(LazyAsset::payloads_loaded(), kHeavyPayloads);
}

TEST_F(LazyLoad, LazyAndEagerLoadsAgree) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    ProjectIO::save(build_document(), project.string());

    std::shared_ptr<Document> eager;
    {
        const ScopedLazyLoad scope(false);
        eager = ProjectIO::load(project.string());
    }
    EXPECT_FALSE(eager->active_chunk()->tie_points_pending());
    const std::shared_ptr<Document> lazy = ProjectIO::load(project.string());
    ASSERT_TRUE(all_pending(*lazy->active_chunk()));
    EXPECT_TRUE(*eager->active_chunk() == *lazy->active_chunk());
}

TEST_F(LazyLoad, SaveCopiesUntouchedPayloadsAndKeepsThemLoadable) {
    for (const char* extension : {".psx", ".psz"}) {
        SCOPED_TRACE(extension);
        TempDir dir;
        const fs::path project = dir.path / (std::string("p") + extension);
        Document original = build_document();
        ProjectIO::save(original, project.string());
        const ZipArchive before = ZipArchive::parse(file_bytes(archive_of(project)));

        const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
        Chunk& chunk = *loaded->active_chunk();

        // Modify one component: the first DEM's heights.
        chunk.elevations().front().data->raster.data[0] += 5.0F;
        original.active_chunk()->elevations().front().data->raster.data[0] += 5.0F;
        ASSERT_EQ(LazyAsset::payloads_loaded() > 0, true);

        LazyAsset::reset_payloads_loaded();
        LazyAsset::reset_payloads_carried();
        ProjectIO::save(*loaded, project.string());
        EXPECT_EQ(LazyAsset::payloads_loaded(), 0U) << "a save must not decode a payload";
        // Everything except the two DEMs was never decoded and is copied.
        EXPECT_EQ(LazyAsset::payloads_carried(), kHeavyPayloads - kElevations);

        // Every entry the save did not have to rewrite has the same bytes.
        const ZipArchive after = ZipArchive::parse(file_bytes(archive_of(project)));
        std::size_t compared = 0;
        for (const ZipEntry& entry : before.entries()) {
            if (entry.name == "doc.xml" || entry.name.find("elevations/") != std::string::npos) {
                continue;
            }
            ASSERT_TRUE(after.contains(entry.name)) << entry.name;
            EXPECT_EQ(after.get(entry.name), entry.data) << entry.name;
            ++compared;
        }
        EXPECT_GT(compared, 5U);

        // The document still reaches its other payloads: the archive they were
        // read from was replaced, and they were re-pointed at the new one.
        EXPECT_TRUE(chunk.tie_points_pending());
        EXPECT_EQ(chunk.point_clouds().size(), kClouds);
        EXPECT_EQ(chunk.models().size(), kModels);
        EXPECT_TRUE(chunk == *original.active_chunk());

        // And a fresh load of the saved project matches component for component.
        const std::shared_ptr<Document> reloaded = ProjectIO::load(project.string());
        const Chunk& again = *reloaded->active_chunk();
        const Chunk& want = *original.active_chunk();
        EXPECT_TRUE(again.tie_points() == want.tie_points());
        EXPECT_TRUE(again.point_clouds() == want.point_clouds());
        EXPECT_TRUE(again.models() == want.models());
        EXPECT_TRUE(again.depth_map_sets() == want.depth_map_sets());
        EXPECT_TRUE(again.elevations() == want.elevations());
        EXPECT_TRUE(again.orthomosaics() == want.orthomosaics());
        EXPECT_TRUE(again == want);
    }
}

TEST_F(LazyLoad, SaveAsLeavesTheSourceUsable) {
    TempDir dir;
    const fs::path project = dir.path / "a.psx";
    const Document original = build_document();
    ProjectIO::save(original, project.string());
    const std::vector<std::uint8_t> archive_before = file_bytes(archive_of(project));

    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    const fs::path copy = dir.path / "b.psx";
    LazyAsset::reset_payloads_loaded();
    ProjectIO::save(*loaded, copy.string());
    EXPECT_EQ(LazyAsset::payloads_loaded(), 0U);
    // Nothing was decoded, so the copy is the same archive byte for byte.
    EXPECT_EQ(file_bytes(archive_of(copy)), archive_before);
    EXPECT_EQ(file_bytes(archive_of(project)), archive_before);
    EXPECT_TRUE(loaded->active_chunk()->tie_points_pending());
    EXPECT_TRUE(*loaded->active_chunk() == *original.active_chunk());
}

TEST_F(LazyLoad, SubsetSaveOverTheSourceDecodesTheDroppedChunks) {
    TempDir dir;
    const fs::path project = dir.path / "two.psx";
    Document original = build_document();
    Chunk& second = original.workspace().add_chunk("second");
    PointCloudAsset& cloud = second.add_point_cloud("only cloud");
    cloud.data->points = {Eigen::Vector3d(7.0, 8.0, 9.0)};
    const std::int32_t kept_id = original.workspace().chunks().front()->id();
    const std::int32_t dropped_id = second.id();
    ProjectIO::save(original, project.string());

    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    // Writing only the first chunk over the project drops the second chunk's
    // entries from the archive its payloads would load from.
    loaded->save(project.string(), {kept_id});
    Chunk* dropped = nullptr;
    for (const auto& chunk : loaded->workspace().chunks()) {
        if (chunk->id() == dropped_id) {
            dropped = chunk.get();
        }
    }
    ASSERT_NE(dropped, nullptr);
    ASSERT_EQ(dropped->point_clouds().size(), 1U);
    EXPECT_EQ(dropped->point_clouds().front().data->points.size(), 1U);

    const std::shared_ptr<Document> reloaded = ProjectIO::load(project.string());
    ASSERT_EQ(reloaded->workspace().chunks().size(), 1U);
    EXPECT_TRUE(*reloaded->active_chunk() == *original.workspace().chunks().front());
}

TEST_F(LazyLoad, DamagedPayloadIsReportedWhenFirstRead) {
    TempDir dir;
    const fs::path project = dir.path / "p.psz";
    ProjectIO::save(build_document(), project.string());
    ZipArchive archive = ZipArchive::parse(file_bytes(project));
    std::string xml = archive.get_text("doc.xml");
    const std::string needle = "<tracks count=\"1\"";
    ASSERT_NE(xml.find(needle), std::string::npos);
    xml.replace(xml.find(needle), needle.size(), "<tracks count=\"5\"");
    archive.add("doc.xml", xml);
    const std::vector<std::uint8_t> bytes = archive.serialise();
    {
        std::ofstream out(project, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }

    // Opening succeeds; the damaged container fails where it is first read.
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    EXPECT_THROW((void)loaded->active_chunk()->tie_points(), ProjectIOError);
    // The rest of the project is unaffected.
    EXPECT_EQ(loaded->active_chunk()->point_clouds().size(), kClouds);
    // An eager load still refuses the project outright.
    const ScopedLazyLoad eager(false);
    EXPECT_THROW(ProjectIO::load(project.string()), ProjectIOError);
}

TEST_F(LazyLoad, ZipStreamWriterCopiesStoredBytes) {
    TempDir dir;
    const std::string source_path = (dir.path / "source.zip").string();
    const std::string copy_path = (dir.path / "copy.zip").string();
    std::vector<std::uint8_t> compressible(50000);
    for (std::size_t i = 0; i < compressible.size(); ++i) {
        compressible[i] = static_cast<std::uint8_t>((i / 100) % 7);
    }
    const std::string text(5000, 'x');
    {
        ZipStreamWriter writer(source_path);
        writer.add("deflated.bin", compressible);
        writer.add("text.txt", text);
        writer.finish();
    }
    {
        const ZipFileReader reader(source_path);
        ZipStreamWriter writer(copy_path);
        writer.add_copy("renamed/deflated.bin", reader, "deflated.bin");
        writer.add_copy("renamed/text.txt", reader, "text.txt");
        writer.finish();
    }
    const ZipFileReader source(source_path);
    const ZipFileReader copy(copy_path);
    EXPECT_EQ(copy.read("renamed/deflated.bin"), compressible);
    EXPECT_EQ(copy.read_text("renamed/text.txt"), text);
    const ZipFileReader::RawInfo a = source.raw_info("deflated.bin");
    const ZipFileReader::RawInfo b = copy.raw_info("renamed/deflated.bin");
    EXPECT_EQ(a.method, b.method);
    EXPECT_EQ(a.crc, b.crc);
    EXPECT_EQ(a.compressed, b.compressed);
    EXPECT_EQ(a.uncompressed, b.uncompressed);
}

TEST_F(LazyLoad, CliReadOnlyCommandLeavesTheProjectAlone) {
    constexpr const char* kCli =
#if defined(ALPHASHAPE_CLI_EXE)
        ALPHASHAPE_CLI_EXE;
#else
        "";
#endif
    if (std::string(kCli).empty()) {
        GTEST_SKIP() << "the CLI was not part of this build (ALPHASHAPE_BUILD_CLI=OFF)";
    }
    std::string cli = kCli;
    std::error_code ec;
    if (!fs::exists(cli, ec)) {
        GTEST_SKIP() << "no alphashape-cli at " << cli;
    }
#if defined(_WIN32)
    std::replace(cli.begin(), cli.end(), '/', '\\');
#endif

    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    ProjectIO::save(build_document(), project.string());
    const std::vector<std::uint8_t> manifest_before = file_bytes(project);
    const std::vector<std::uint8_t> archive_before = file_bytes(archive_of(project));
    const auto mtime_before = fs::last_write_time(archive_of(project));
    const fs::path out = dir.path / "dem.tif";

    const platform::ProcessResult result = platform::run_process_capture(
        {cli, "--project", project.string(), "--task", "ExportDem", "--set",
         "path=" + out.string()});
    ASSERT_EQ(result.exit_code, 0) << result.output;
    EXPECT_TRUE(fs::exists(out));

    EXPECT_EQ(file_bytes(project), manifest_before);
    EXPECT_EQ(file_bytes(archive_of(project)), archive_before);
    EXPECT_EQ(fs::last_write_time(archive_of(project)), mtime_before);
}


// ---------------------------------------------------------------------------
// Per-slot decoding
// ---------------------------------------------------------------------------

namespace {

/// The slot of `slots` whose id is not `id`.
template <class Slots>
std::int32_t other_id(const Slots& slots, std::int32_t id) {
    for (const auto& slot : slots) {
        if (slot.id != id) {
            return slot.id;
        }
    }
    return -1;
}

}  // namespace

TEST_F(LazyLoad, TouchingOneSlotDecodesOnlyThatSlot) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    const Document original = build_document();
    ProjectIO::save(original, project.string());
    const Chunk& expected = *original.workspace().chunks().front();

    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    Chunk& chunk = *loaded->active_chunk();
    ASSERT_TRUE(all_pending(chunk));
    LazyAsset::reset_payloads_loaded();

    // A lookup that finds nothing decodes nothing.
    EXPECT_EQ(chunk.elevation_slot(-1), nullptr);
    EXPECT_EQ(chunk.elevation_slot(100000), nullptr);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 0U);

    // One DEM by key: only that DEM is decoded, the other stays in the archive.
    const std::int32_t dem_id = chunk.elevations_unloaded().front().id;
    const std::int32_t other_dem = other_id(chunk.elevations_unloaded(), dem_id);
    const ElevationAsset* dem = chunk.elevation_slot(dem_id);
    ASSERT_NE(dem, nullptr);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 1U);
    EXPECT_FALSE(dem->pending());
    EXPECT_TRUE(find_asset(chunk.elevations_unloaded(), other_dem)->pending());
    EXPECT_TRUE(*dem->data == *find_asset(expected.elevations_unloaded(), dem_id)->data);

    // The active DEM, through the legacy accessor, decodes just the active slot.
    const std::int32_t active_dem = chunk.active_elevation_id();
    ASSERT_NE(active_dem, dem_id) << "the fixture makes the last DEM active";
    const Chunk& view = chunk;
    EXPECT_TRUE(view.elevation() == *find_asset(expected.elevations_unloaded(), active_dem)->data);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 2U);
    EXPECT_EQ(chunk.active_elevation_slot(), chunk.elevation_slot(active_dem));
    EXPECT_EQ(LazyAsset::payloads_loaded(), 2U) << "a second access costs nothing";

    // The same holds for the other kinds: one slot each.
    EXPECT_FALSE(view.point_cloud().points.empty());
    EXPECT_NE(chunk.active_depth_maps_slot(), nullptr);
    EXPECT_FALSE(view.depth_maps().empty());
    EXPECT_NE(chunk.active_model_slot(), nullptr);
    EXPECT_FALSE(view.model().vertices.empty());
    EXPECT_NE(chunk.active_orthomosaic_slot(), nullptr);
    EXPECT_FALSE(view.orthomosaic().raster.data.empty());
    EXPECT_EQ(LazyAsset::payloads_loaded(), 2U + 4U);
    EXPECT_EQ(std::count_if(chunk.point_clouds_unloaded().begin(),
                            chunk.point_clouds_unloaded().end(),
                            [](const PointCloudAsset& slot) { return slot.pending(); }),
              static_cast<std::ptrdiff_t>(kClouds - 1));
    EXPECT_TRUE(chunk.tie_points_pending());

    // The whole-vector accessor still decodes every slot of its kind.
    EXPECT_EQ(chunk.point_clouds().size(), kClouds);
    EXPECT_EQ(LazyAsset::payloads_loaded(), 2U + 4U + (kClouds - 1U));
    EXPECT_EQ(chunk.orthomosaics().size(), kOrthos);
    EXPECT_TRUE(chunk == expected);
}

TEST_F(LazyLoad, ExportDemTouchesOnlyTheActiveDem) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    ProjectIO::save(build_document(), project.string());
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    Chunk& chunk = *loaded->active_chunk();
    const std::int32_t active_dem = chunk.active_elevation_id();
    const std::int32_t other_dem = other_id(chunk.elevations_unloaded(), active_dem);

    Params params = make_params(builtin_registry().require("ExportDem"));
    params.set("path", ParamValue{(dir.path / "dem.tif").string()});
    LazyAsset::reset_payloads_loaded();
    run_task(builtin_registry(), *loaded, "ExportDem", params);
    EXPECT_TRUE(fs::exists(dir.path / "dem.tif"));
    EXPECT_EQ(LazyAsset::payloads_loaded(), 1U);
    EXPECT_FALSE(find_asset(chunk.elevations_unloaded(), active_dem)->pending());
    EXPECT_TRUE(find_asset(chunk.elevations_unloaded(), other_dem)->pending());
}

// ---------------------------------------------------------------------------
// Depth-map store tiles
// ---------------------------------------------------------------------------

namespace {

constexpr int kStoreWidth = 600;
constexpr int kStoreHeight = 520;

/// A two-by-two tile store for camera 0, written under `root`.
DepthMapStore make_depth_store(const fs::path& root) {
    DepthMapInfo info;
    info.camera_id = 0;
    info.width = kStoreWidth;
    info.height = kStoreHeight;
    info.downscale = 2;
    info.tile_size = 512;
    DepthMapStore store = DepthMapStore::create(root, {info});
    const DepthMapInfo* made = store.info(0);
    for (int ty = 0; ty < made->tile_rows; ++ty) {
        for (int tx = 0; tx < made->tile_cols; ++tx) {
            DepthTile tile;
            tile.width = std::min(made->tile_size, kStoreWidth - tx * made->tile_size);
            tile.height = std::min(made->tile_size, kStoreHeight - ty * made->tile_size);
            tile.depth.resize(static_cast<std::size_t>(tile.width) *
                              static_cast<std::size_t>(tile.height));
            for (std::size_t i = 0; i < tile.depth.size(); ++i) {
                tile.depth[i] = static_cast<float>(tx * 7 + ty * 3) + static_cast<float>(i % 13);
            }
            store.write_tile(0, tx, ty, tile);
        }
    }
    return store;
}

/// The tile files currently in a store's directory.
std::size_t tile_files_in(const fs::path& root) {
    std::size_t count = 0;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ".dmt") {
            ++count;
        }
    }
    return count;
}

/// A document with the fixture's payloads plus a store-backed depth-map set.
Document build_document_with_store(const fs::path& store_root) {
    Document document = build_document();
    document.active_chunk()->set_depth_map_store(
        std::make_shared<const DepthMapStore>(make_depth_store(store_root)));
    return document;
}

void expect_same_store(const DepthMapStore& want, const DepthMapStore& got) {
    ASSERT_EQ(want.maps().size(), got.maps().size());
    for (const DepthMapInfo& info : want.maps()) {
        const DepthMapInfo* other = got.info(info.camera_id);
        ASSERT_NE(other, nullptr);
        EXPECT_EQ(other->tile_cols, info.tile_cols);
        EXPECT_EQ(other->tile_rows, info.tile_rows);
        for (int ty = 0; ty < info.tile_rows; ++ty) {
            for (int tx = 0; tx < info.tile_cols; ++tx) {
                DepthTile a;
                DepthTile b;
                ASSERT_TRUE(want.read_tile(info.camera_id, tx, ty, a));
                ASSERT_TRUE(got.read_tile(info.camera_id, tx, ty, b));
                EXPECT_EQ(a.width, b.width);
                EXPECT_EQ(a.height, b.height);
                EXPECT_EQ(a.depth, b.depth) << "tile " << tx << "," << ty;
            }
        }
    }
}

}  // namespace

TEST_F(LazyLoad, DepthStoreTilesAreExtractedOnFirstRead) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    const Document original = build_document_with_store(dir.path / "origin");
    ProjectIO::save(original, project.string());

    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    const std::shared_ptr<const DepthMapStore> store = loaded->active_chunk()->depth_map_store();
    ASSERT_NE(store, nullptr);
    ASSERT_EQ(store->maps().size(), 1U);

    // Open extracted the manifest only: no tile exists yet.
    EXPECT_EQ(tile_files_in(store->root()), 0U);
    EXPECT_EQ(store->lazy_tiles_extracted(), 0U);
    EXPECT_TRUE(fs::exists(store->root() / "depth_maps.json"));
    // Completeness is known from the archive without extracting.
    EXPECT_TRUE(store->is_complete(0));
    EXPECT_EQ(store->lazy_tiles_extracted(), 0U);

    // The first read extracts that tile, into the scratch layout an eager open
    // would have produced.
    DepthTile tile;
    ASSERT_TRUE(store->read_tile(0, 1, 0, tile));
    EXPECT_EQ(store->lazy_tiles_extracted(), 1U);
    EXPECT_EQ(tile_files_in(store->root()), 1U);
    EXPECT_TRUE(fs::is_regular_file(store->root() / "0" / "0_1.dmt"));
    DepthTile want;
    ASSERT_TRUE(original.active_chunk()->depth_map_store()->read_tile(0, 1, 0, want));
    EXPECT_EQ(tile.depth, want.depth);

    // A second read does not extract again.
    ASSERT_TRUE(store->read_tile(0, 1, 0, tile));
    EXPECT_EQ(store->lazy_tiles_extracted(), 1U);

    // The remaining tiles follow the same way, and then the store equals the original.
    expect_same_store(*original.active_chunk()->depth_map_store(), *store);
    EXPECT_EQ(store->lazy_tiles_extracted(), 4U);
    EXPECT_EQ(tile_files_in(store->root()), 4U);
}

TEST_F(LazyLoad, EagerLoadExtractsDepthStoreTilesAtOpen) {
    TempDir dir;
    const fs::path project = dir.path / "p.psx";
    ProjectIO::save(build_document_with_store(dir.path / "origin"), project.string());

    const ScopedLazyLoad eager(false);
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    const std::shared_ptr<const DepthMapStore> store = loaded->active_chunk()->depth_map_store();
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(tile_files_in(store->root()), 4U);
    EXPECT_EQ(store->lazy_tiles_extracted(), 0U);
}

TEST_F(LazyLoad, SaveAfterPartialLoadRoundTripsEverySlot) {
    for (const char* extension : {".psx", ".psz"}) {
        SCOPED_TRACE(extension);
        TempDir dir;
        const fs::path project = dir.path / (std::string("p") + extension);
        Document original = build_document_with_store(dir.path / "origin");
        ProjectIO::save(original, project.string());

        const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
        Chunk& chunk = *loaded->active_chunk();
        // Touch one DEM (and edit it), one tile of the store, and nothing else.
        const std::int32_t dem_id = chunk.elevations_unloaded().front().id;
        chunk.elevation_slot(dem_id)->data->raster.data[1] += 3.0F;
        original.active_chunk()->elevation_slot(dem_id)->data->raster.data[1] += 3.0F;
        DepthTile tile;
        ASSERT_TRUE(chunk.depth_map_store()->read_tile(0, 0, 0, tile));
        ASSERT_LT(chunk.depth_map_store()->lazy_tiles_extracted(), 4U);

        LazyAsset::reset_payloads_loaded();
        ProjectIO::save(*loaded, project.string());
        EXPECT_EQ(LazyAsset::payloads_loaded(), 0U) << "a save must not decode a payload";
        // Saving a store that is still partly in the old archive extracts the rest first.
        EXPECT_EQ(chunk.depth_map_store()->lazy_tiles_extracted(), 4U);

        // The document is still usable against the replaced archive.
        EXPECT_TRUE(chunk == *original.active_chunk());
        expect_same_store(*original.active_chunk()->depth_map_store(), *chunk.depth_map_store());

        // And a fresh load, lazy or eager, holds every slot identically.
        for (const bool lazy : {true, false}) {
            const ScopedLazyLoad scope(lazy);
            const std::shared_ptr<Document> again = ProjectIO::load(project.string());
            EXPECT_TRUE(*again->active_chunk() == *original.active_chunk());
            ASSERT_NE(again->active_chunk()->depth_map_store(), nullptr);
            expect_same_store(*original.active_chunk()->depth_map_store(),
                              *again->active_chunk()->depth_map_store());
        }
    }
}

TEST_F(LazyLoad, SubsetSaveKeepsADroppedChunksDepthStore) {
    TempDir dir;
    const fs::path project = dir.path / "two.psx";
    Document original = build_document_with_store(dir.path / "origin");
    Chunk& second = original.workspace().add_chunk("second");
    second.add_point_cloud("only cloud").data->points = {Eigen::Vector3d(1.0, 2.0, 3.0)};
    const std::int32_t kept_id = original.workspace().chunks().front()->id();
    const std::int32_t dropped_id = second.id();
    ProjectIO::save(original, project.string());

    // Open lazily and save only the first chunk over the project.
    const std::shared_ptr<Document> loaded = ProjectIO::load(project.string());
    Chunk* first = loaded->workspace().chunks().front().get();
    ASSERT_EQ(first->id(), kept_id);
    loaded->save(project.string(), {kept_id});
    // The kept chunk's store was saved whole; its tiles all read back.
    expect_same_store(*original.workspace().chunks().front()->depth_map_store(),
                      *first->depth_map_store());
    const std::shared_ptr<Document> reloaded = ProjectIO::load(project.string());
    ASSERT_EQ(reloaded->workspace().chunks().size(), 1U);
    EXPECT_NE(dropped_id, reloaded->active_chunk()->id());
    expect_same_store(*original.workspace().chunks().front()->depth_map_store(),
                      *reloaded->active_chunk()->depth_map_store());
}

// ---------------------------------------------------------------------------
// Raw copy integrity
// ---------------------------------------------------------------------------

namespace {

/// DEM-like float data: a smooth surface with a little texture, which deflates
/// about as well as a real elevation raster.
std::vector<std::uint8_t> large_payload(std::size_t bytes) {
    std::vector<float> values(bytes / sizeof(float));
    for (std::size_t i = 0; i < values.size(); ++i) {
        const double x = static_cast<double>(i % 4096);
        const double y = static_cast<double>(i / 4096);
        values[i] = static_cast<float>(100.0 + 20.0 * std::sin(x * 0.002) +
                                       15.0 * std::cos(y * 0.003) +
                                       0.05 * static_cast<double>((i * 2654435761U) % 97U));
    }
    std::vector<std::uint8_t> out(values.size() * sizeof(float));
    std::copy_n(reinterpret_cast<const std::uint8_t*>(values.data()), out.size(), out.begin());
    return out;
}

double milliseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

}  // namespace

// Measures what verifying a raw copy costs against the work the copy avoids.
// The avoided work is counted at its minimum: inflate plus re-deflate, without
// the decode and encode of the payload's own format around them. The numbers go
// to the test log; the decision recorded in zip.cpp (kVerifyRawCopies) follows
// them.
TEST(ZipRawCopyVerifyCost, VerificationCostAgainstTheTimeASaveAvoids) {
    TempDir dir;
    const std::string source_path = (dir.path / "source.zip").string();
    const std::vector<std::uint8_t> payload = large_payload(std::size_t(96) << 20);
    {
        ZipStreamWriter writer(source_path);
        writer.add("big.bin", payload);
        writer.finish();
    }
    const ZipFileReader reader(source_path);
    const ZipFileReader::RawInfo info = reader.raw_info("big.bin");

    const auto best_of = [](int runs, const auto& fn) {
        double best = 1.0e300;
        for (int i = 0; i < runs; ++i) {
            const auto start = std::chrono::steady_clock::now();
            fn();
            best = std::min(best, milliseconds_since(start));
        }
        return best;
    };

    const double verify_ms = best_of(3, [&] { reader.verify("big.bin"); });
    std::uint64_t seen = 0;
    const double raw_ms = best_of(3, [&] {
        seen = 0;
        reader.for_each_raw_chunk("big.bin",
                                  [&seen](const std::uint8_t*, std::size_t n) { seen += n; });
    });
    EXPECT_EQ(seen, info.compressed);
    const double recode_ms = best_of(2, [&] {
        const std::vector<std::uint8_t> bytes = reader.read("big.bin");
        ZipStreamWriter writer((dir.path / "recoded.zip").string());
        writer.add("big.bin", bytes);
        writer.finish();
    });
    const double saved_ms = std::max(recode_ms - raw_ms, 1.0e-3);
    std::cout << "[ZipRawCopyVerifyCost] payload=" << (payload.size() >> 20)
              << " MiB compressed=" << (info.compressed >> 20) << " MiB verify=" << verify_ms
              << " ms raw_read=" << raw_ms << " ms inflate+deflate=" << recode_ms
              << " ms verify/saved=" << (verify_ms / saved_ms)
              << " verifies_raw_copies=" << ZipStreamWriter::verifies_raw_copies() << std::endl;
    EXPECT_LT(verify_ms, recode_ms);
    ADD_FAILURE() << "TEMP-MEASUREMENT verify=" << verify_ms << " raw=" << raw_ms << " recode=" << recode_ms << " ratio=" << (verify_ms / saved_ms);
}

TEST(ZipRawCopyVerifyCost, CopyChecksTheLocalHeaderAndThePayload) {
    TempDir dir;
    const std::string source_path = (dir.path / "source.zip").string();
    const std::string copy_path = (dir.path / "copy.zip").string();
    std::vector<std::uint8_t> payload(200000);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<std::uint8_t>((i * i / 7U) % 251U);
    }
    {
        ZipStreamWriter writer(source_path);
        writer.add("a.bin", payload);
        writer.finish();
    }
    // An intact entry copies.
    {
        const ZipFileReader reader(source_path);
        ZipStreamWriter writer(copy_path);
        EXPECT_NO_THROW(writer.add_copy("a.bin", reader, "a.bin"));
        writer.finish();
    }

    // Flip one byte in the middle of the stored data.
    std::vector<std::uint8_t> bytes = file_bytes(source_path);
    std::uint64_t data_start = 0;
    std::uint64_t compressed = 0;
    {
        const ZipFileReader reader(source_path);
        compressed = reader.raw_info("a.bin").compressed;
        const std::string name = "a.bin";
        const auto it = std::search(bytes.begin(), bytes.end(), name.begin(), name.end());
        ASSERT_NE(it, bytes.end());
        const auto name_at = static_cast<std::uint64_t>(it - bytes.begin());
        const std::uint64_t extra_len = static_cast<std::uint64_t>(bytes[name_at - 2]) |
                                        (static_cast<std::uint64_t>(bytes[name_at - 1]) << 8U);
        data_start = name_at + name.size() + extra_len;
    }
    ASSERT_GT(compressed, 16U);
    bytes[static_cast<std::size_t>(data_start + compressed / 2)] ^= 0x55U;
    {
        std::ofstream out(source_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
    }
    const ZipFileReader damaged(source_path);
    EXPECT_THROW(damaged.verify("a.bin"), ProjectIOError);
    ZipStreamWriter writer((dir.path / "copy2.zip").string());
    if (ZipStreamWriter::verifies_raw_copies()) {
        EXPECT_THROW(writer.add_copy("a.bin", damaged, "a.bin"), ProjectIOError);
        EXPECT_FALSE(writer.contains("a.bin")) << "a refused copy leaves no entry behind";
    } else {
        EXPECT_NO_THROW(writer.add_copy("a.bin", damaged, "a.bin"));
    }
    writer.finish();
}

}  // namespace alphashape
