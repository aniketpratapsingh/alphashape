// Checkpoint.*: progress files for resumable builds (common/tasks/checkpoint.hpp), the
// persistent scratch tree they live in, and the per-task resume behaviour built on them.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <Eigen/Core>

#include "dense_fixture.hpp"

#include "base/io/scratch_dir.hpp"
#include "base/platform/env.hpp"
#include "base/platform/process.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/dem_builder.hpp"
#include "common/algorithm/ortho/build_orthomosaic_task.hpp"
#include "common/algorithm/stereo/build_depth_maps_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/project_io.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/tasks/registry.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A unique directory under the system temp dir, removed when it goes out of scope.
class TempTree {
public:
    TempTree() {
        dir_ = fs::temp_directory_path() /
               ("alphashape_checkpoint_" + std::to_string(platform::process_id()) + "_" +
                std::to_string(counter_++));
        std::error_code ec;
        fs::remove_all(dir_, ec);
        fs::create_directories(dir_, ec);
    }
    ~TempTree() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    TempTree(const TempTree&) = delete;
    TempTree& operator=(const TempTree&) = delete;
    fs::path path(const std::string& name) const { return dir_ / name; }

private:
    static int counter_;
    fs::path dir_;
};

int TempTree::counter_ = 0;

void write_text(const fs::path& file, const std::string& text) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out << text;
}

/// The resumable folders of `task` that this process created (unsaved documents keep their
/// scratch under the system temporary directory, with the process id in the name).
std::vector<fs::path> resume_dirs(const std::string& task) {
    std::vector<fs::path> found;
    const std::string prefix = "resume-" + task + "-";
    const std::string suffix = "-p" + std::to_string(platform::process_id());
    std::error_code ec;
    for (fs::directory_iterator it(system_scratch_parent(), ec), end; !ec && it != end;
         it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.rfind(prefix, 0) == 0 && name.find(suffix) != std::string::npos) {
            found.push_back(it->path());
        }
    }
    return found;
}

void clear_resume_dirs() {
    for (const char* task : {"BuildDepthMaps", "BuildModel", "BuildDem", "BuildOrthomosaic"}) {
        for (const fs::path& dir : resume_dirs(task)) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
}

/// Folders of `task` that still hold a progress file.
std::size_t interrupted_dirs(const std::string& task) {
    std::size_t count = 0;
    for (const fs::path& dir : resume_dirs(task)) {
        count += fs::exists(dir / "progress.json") ? 1U : 0U;
    }
    return count;
}

/// A Progress that sets its cancel flag from the first report `when` accepts. The flag latches.
struct CancelWhen {
    std::function<bool(const std::string&, double)> when;
    bool cancel = false;

    Progress progress() {
        Progress out;
        out.report = [this](const std::string& stage, double fraction) {
            if (!cancel && when && when(stage, fraction)) {
                cancel = true;
            }
        };
        out.cancelled = [this]() { return cancel; };
        return out;
    }
};

std::string read_text(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

std::size_t count_of(const std::string& text, const std::string& needle) {
    std::size_t count = 0;
    for (std::size_t at = text.find(needle); at != std::string::npos;
         at = text.find(needle, at + needle.size())) {
        ++count;
    }
    return count;
}

// -- BuildDepthMaps ---------------------------------------------------------------

constexpr int kDepthDownscale = 8;  // 480x360 fixtures -> 60x45 maps

Params depth_params(bool resume) {
    Params params = make_params(builtin_registry().require("BuildDepthMaps"));
    params.set("downscale", ParamValue{static_cast<std::int64_t>(kDepthDownscale)});
    params.set("filter_mode", ParamValue{std::string{"mild"}});
    params.set("resume", ParamValue{resume});
    return params;
}

void run_depth(Document& document, bool resume, const Progress& progress = {}) {
    Params params = depth_params(resume);
    run_task(builtin_registry(), document, "BuildDepthMaps", params, progress);
}

/// Cancel as soon as `finished` of `total` cameras are done (the task reports exactly
/// finished / total at that camera boundary and then stops).
void run_depth_cancelled_after(Document& document, bool resume, std::size_t finished,
                               std::size_t total) {
    const double at = static_cast<double>(finished) / static_cast<double>(total);
    CancelWhen cancel;
    cancel.when = [at](const std::string& stage, double fraction) {
        return stage == "buildDepthMaps" && fraction >= at;
    };
    Params params = depth_params(resume);
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildDepthMaps", params,
                          cancel.progress()),
                 CancelledError);
}

bool same_maps(const std::vector<DepthMap>& a, const std::vector<DepthMap>& b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].camera_id != b[i].camera_id || a[i].filter_mode != b[i].filter_mode ||
            a[i].downscale != b[i].downscale || a[i].depths != b[i].depths ||
            a[i].normals != b[i].normals || a[i].confidence != b[i].confidence ||
            a[i].flags != b[i].flags) {
            return false;
        }
    }
    return true;
}

/// Scoped ALPHASHAPE_MEMORY_LIMIT_MB; an empty previous value restores "unset".
class ScopedMemoryLimit {
public:
    explicit ScopedMemoryLimit(const std::string& megabytes)
        : previous_(platform::get_env("ALPHASHAPE_MEMORY_LIMIT_MB")) {
        platform::set_env("ALPHASHAPE_MEMORY_LIMIT_MB", megabytes);
    }
    ~ScopedMemoryLimit() { platform::set_env("ALPHASHAPE_MEMORY_LIMIT_MB", previous_); }
    ScopedMemoryLimit(const ScopedMemoryLimit&) = delete;
    ScopedMemoryLimit& operator=(const ScopedMemoryLimit&) = delete;

private:
    std::string previous_;
};

/// Sets the log level and sink for a scope and always restores the logger, so a
/// throwing build cannot leave a sink that points at destroyed test locals.
class ScopedLogSink {
public:
    ScopedLogSink(LogLevel level, Log::Sink sink) : previous_level_(Log::level()) {
        Log::set_level(level);
        Log::set_sink(std::move(sink));
    }
    ~ScopedLogSink() {
        Log::set_sink({});
        Log::set_level(previous_level_);
    }
    ScopedLogSink(const ScopedLogSink&) = delete;
    ScopedLogSink& operator=(const ScopedLogSink&) = delete;

private:
    LogLevel previous_level_;
};

}  // namespace

TEST(Checkpoint, KeysChangeWithInputs) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("keys");
    const Checkpoint base(dir, "BuildDem", 11U, 22U);
    const std::string key = base.unit_key("tile:3:4");
    EXPECT_EQ(key.size(), 16U);

    // The same identity, inputs and parameters give the same key; any change gives another.
    EXPECT_EQ(key, Checkpoint(path("keys2"), "BuildDem", 11U, 22U).unit_key("tile:3:4"));
    EXPECT_NE(key, base.unit_key("tile:4:3"));
    EXPECT_NE(key, Checkpoint(path("keys3"), "BuildDem", 12U, 22U).unit_key("tile:3:4"));
    EXPECT_NE(key, Checkpoint(path("keys4"), "BuildDem", 11U, 23U).unit_key("tile:3:4"));

    // The fingerprints behind the hashes: a parameter value, and a camera pose.
    Params params = make_params(builtin_registry().require("BuildDem"));
    const std::uint64_t before = params_fingerprint(params);
    params.set("resolution", ParamValue{0.5});
    EXPECT_NE(params_fingerprint(params), before);
    Params with_resume = make_params(builtin_registry().require("BuildDem"));
    const std::uint64_t plain = params_fingerprint(with_resume);
    // `resume` itself never changes the fingerprint, so a re-queued job finds its own folder.
    if (with_resume.declares("resume")) {
        with_resume.set("resume", ParamValue{true});
    }
    EXPECT_EQ(params_fingerprint(with_resume), plain);

    Chunk chunk("c");
    Camera camera;
    camera.id = 1;
    camera.enabled = true;
    chunk.cameras().push_back(camera);
    const std::uint64_t inputs = chunk_input_hash(chunk);
    EXPECT_EQ(chunk_input_hash(chunk), inputs);
    chunk.cameras().front().pose(0, 3) = 1.5;
    EXPECT_NE(chunk_input_hash(chunk), inputs);
    const std::uint64_t posed = chunk_input_hash(chunk);
    auto frame = std::make_shared<Frame>("frame_a.jpg", 640, 480);
    frame->set_camera_id(1);
    chunk.frames().push_back(frame);
    EXPECT_NE(chunk_input_hash(chunk), posed) << "a new input frame changes the inputs";
    const std::uint64_t with_frame = chunk_input_hash(chunk);
    frame->set_path("frame_b.jpg");
    EXPECT_NE(chunk_input_hash(chunk), with_frame) << "another frame path changes the inputs";
}

TEST(Checkpoint, HashCoversTiePoints) {
    Chunk chunk("c");
    const std::uint64_t empty = chunk_input_hash(chunk);
    Track track;
    track.point = Eigen::Vector3d(1.0, 2.0, 3.0);
    track.observations.push_back(Observation{1, 0});
    chunk.tie_points().tracks.push_back(track);
    const std::uint64_t with_track = chunk_input_hash(chunk);
    EXPECT_NE(with_track, empty) << "a tie point changes a BuildModel/BuildDem input";

    chunk.tie_points().tracks.front().point = Eigen::Vector3d(1.0, 2.0, 4.0);
    EXPECT_NE(chunk_input_hash(chunk), with_track) << "a moved tie point changes the bbox";
    const std::uint64_t moved = chunk_input_hash(chunk);
    chunk.tie_points().tracks.front().observations.front().camera_id = 2;
    EXPECT_NE(chunk_input_hash(chunk), moved) << "a tie point's observation set changed";
}

TEST(Checkpoint, HashCoversChunkCrsAndSlots) {
    Chunk chunk("c");
    CRS projected;
    projected.epsg = 32633;
    CRS geographic;
    geographic.epsg = 4326;
    chunk.crs() = projected;
    const std::uint64_t base = chunk_input_hash(chunk);

    CRS edited = projected;
    edited.wkt = "custom WKT";
    chunk.crs() = edited;
    EXPECT_NE(chunk_input_hash(chunk), base) << "the chunk CRS changed";
    chunk.crs() = projected;

    chunk.set_camera_crs(geographic);
    EXPECT_NE(chunk_input_hash(chunk), base) << "the camera CRS slot changed";
    chunk.clear_camera_crs();
    chunk.set_marker_crs(geographic);
    EXPECT_NE(chunk_input_hash(chunk), base) << "the marker CRS slot changed";
    chunk.clear_marker_crs();
    chunk.set_world_crs(geographic);
    EXPECT_NE(chunk_input_hash(chunk), base) << "the world CRS slot changed";
    chunk.clear_world_crs();
    chunk.transform()(0, 3) = 12.5;
    EXPECT_NE(chunk_input_hash(chunk), base) << "the chunk transform changed";
}

TEST(Checkpoint, HashCoversShapes) {
    Chunk chunk("c");
    Shape boundary;
    boundary.id = 1;
    boundary.type = ShapeType::Polygon;
    boundary.layer = "boundary";
    boundary.vertices = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0),
                         Eigen::Vector3d(0, 1, 0)};
    chunk.shapes().features.push_back(boundary);
    const std::vector<std::string> layers = {"boundary"};
    const std::uint64_t base = chunk_input_hash(chunk, layers);
    EXPECT_NE(base, chunk_input_hash(chunk, {"seamlines"}))
        << "a shape in another layer is not this task's input";

    chunk.shapes().features.front().vertices[0] = Eigen::Vector3d(0, 0, 1);
    EXPECT_NE(chunk_input_hash(chunk, layers), base) << "a boundary vertex changed";
    const std::uint64_t moved = chunk_input_hash(chunk, layers);
    chunk.shapes().features.front().attributes["camera"] = "2";
    EXPECT_NE(chunk_input_hash(chunk, layers), moved) << "a seam constraint attribute changed";
    chunk.shapes().features.front().layer = "seamlines";
    EXPECT_NE(chunk_input_hash(chunk, layers), moved) << "the boundary shape left the layer";
    const std::uint64_t seam = chunk_input_hash(chunk, {"seamlines"});
    chunk.shapes().features.front().vertices[2] = Eigen::Vector3d(0, 1, 1);
    EXPECT_NE(chunk_input_hash(chunk, {"seamlines"}), seam) << "a seam shape moved";
}

TEST(Checkpoint, HashCoversElevationGeoreferencing) {
    Chunk chunk("c");
    ElevationAsset& slot = chunk.add_elevation("DEM");
    Elevation& dem = *slot.data;
    dem.raster.grid.width = 10;
    dem.raster.grid.height = 10;
    dem.raster.grid.origin_x = -5.0;
    dem.raster.grid.origin_y = 5.0;
    dem.raster.grid.pixel_size_x = 0.5;
    dem.raster.grid.pixel_size_y = 0.5;
    dem.crs.epsg = 32633;
    dem.nodata = -32767.0F;

    std::uint64_t expected = chunk_input_hash(chunk);
    dem.raster.grid.origin_x = -4.5;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "origin_x changed";
    expected = chunk_input_hash(chunk);
    dem.raster.grid.origin_y = 4.5;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "origin_y changed";
    expected = chunk_input_hash(chunk);
    dem.raster.grid.pixel_size_x = 0.25;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "pixel_size_x changed";
    expected = chunk_input_hash(chunk);
    dem.raster.grid.pixel_size_y = 0.25;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "pixel_size_y changed";
    expected = chunk_input_hash(chunk);
    dem.crs.epsg = 4326;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "the DEM CRS changed";
    expected = chunk_input_hash(chunk);
    dem.nodata = -9999.0F;
    EXPECT_NE(chunk_input_hash(chunk), expected) << "the DEM nodata changed";
}

TEST(Checkpoint, HashCoversSensorType) {
    Chunk chunk("c");
    Camera camera;
    camera.id = 1;
    camera.sensor_id = 0;
    camera.enabled = true;
    chunk.cameras().push_back(camera);
    Sensor sensor;
    sensor.type = CameraType::Frame;
    sensor.width = 640;
    sensor.height = 480;
    chunk.sensors().push_back(sensor);
    const std::uint64_t base = camera_input_hash(chunk);
    chunk.sensors().front().type = CameraType::Fisheye;
    EXPECT_NE(camera_input_hash(chunk), base) << "the sensor type changed";
    chunk.sensors().front().type = CameraType::Frame;
    EXPECT_EQ(camera_input_hash(chunk), base);
}

TEST(Checkpoint, HashCoversFrameFileStat) {
    const TempTree tree;
    Chunk chunk("c");
    Camera camera;
    camera.id = 1;
    camera.enabled = true;
    chunk.cameras().push_back(camera);
    const fs::path photo = tree.path("photo.bin");
    write_text(photo, "1234");
    auto frame = std::make_shared<Frame>(photo.string(), 640, 480);
    frame->set_camera_id(1);
    chunk.frames().push_back(frame);
    const std::uint64_t base = camera_input_hash(chunk);

    std::error_code ec;
    fs::last_write_time(photo, fs::file_time_type::clock::now() - std::chrono::hours(48), ec);
    ASSERT_FALSE(ec);
    const std::uint64_t retimed = camera_input_hash(chunk);
    EXPECT_NE(retimed, base) << "the frame file's mtime changed";

    write_text(photo, "12345678");
    EXPECT_NE(camera_input_hash(chunk), retimed) << "the frame file's size changed";
}

TEST(Checkpoint, HashCoversDepthMapRevision) {
    Chunk chunk("c");
    DepthMapsAsset& slot = chunk.add_depth_maps("maps");
    DepthMap map;
    map.camera_id = 1;
    map.width = 2;
    map.height = 2;
    map.depths = {0.0F, 0.0F, 0.0F, 0.0F};
    map.filter_mode = 0;
    slot.data->push_back(map);
    stamp_depth_map_set(slot, 1, 0x11U);
    const std::uint64_t rev1 = chunk_input_hash(chunk);

    stamp_depth_map_set(slot, 2, 0x11U);
    EXPECT_NE(chunk_input_hash(chunk), rev1) << "the depth-map set revision changed";
    const std::uint64_t rev2 = chunk_input_hash(chunk);
    slot.data->front().filter_mode = 1;
    EXPECT_NE(chunk_input_hash(chunk), rev2) << "a map's filter metadata changed";
}

TEST(Checkpoint, HashCoversPointCloudContent) {
    Chunk chunk("c");
    PointCloudAsset& slot = chunk.add_point_cloud("cloud");
    slot.data->points = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0)};
    const std::uint64_t base = chunk_input_hash(chunk);
    slot.data->points[1] = Eigen::Vector3d(1, 0, 1);
    EXPECT_NE(chunk_input_hash(chunk), base) << "same point count, one point moved";
    const std::uint64_t moved = chunk_input_hash(chunk);
    slot.data->normals = {Eigen::Vector3f(0, 0, 1), Eigen::Vector3f(0, 0, 1)};
    EXPECT_NE(chunk_input_hash(chunk), moved) << "point normals added";
}

TEST(Checkpoint, HashCoversModelContent) {
    Chunk chunk("c");
    ModelAsset& slot = chunk.add_model("mesh");
    slot.data->vertices = {Eigen::Vector3d(0, 0, 0), Eigen::Vector3d(1, 0, 0),
                           Eigen::Vector3d(0, 1, 0)};
    slot.data->faces = {Eigen::Vector3i(0, 1, 2)};
    const std::uint64_t base = chunk_input_hash(chunk);
    slot.data->vertices[2] = Eigen::Vector3d(0, 1, 1);
    EXPECT_NE(chunk_input_hash(chunk), base) << "same counts, one vertex moved";
    const std::uint64_t moved = chunk_input_hash(chunk);
    slot.data->faces[0] = Eigen::Vector3i(0, 2, 1);
    EXPECT_NE(chunk_input_hash(chunk), moved) << "the face index changed";
}

TEST(Checkpoint, CorruptProgressStartsOver) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("corrupt");
    std::error_code ec;
    fs::create_directories(dir, ec);
    {
        Checkpoint first(dir, "BuildModel", 1U, 2U);
        first.mark(first.unit_key("histogram"), "ok");
        first.flush();
    }
    // A leftover intermediate file of that run.
    write_text(dir / "leftover.bin", "stale");
    ASSERT_TRUE(fs::exists(dir / "progress.json"));

    // Unparseable file: warning, clean start, the leftover is gone.
    write_text(dir / "progress.json", "{\"version\":1,\"units\":[{\"key\":");
    {
        const Checkpoint again(dir, "BuildModel", 1U, 2U);
        EXPECT_FALSE(again.resumed());
        EXPECT_FALSE(again.rejection().empty());
        EXPECT_EQ(again.unit_count(), 0U);
        EXPECT_FALSE(fs::exists(dir / "leftover.bin"));
    }

    // A well-formed file for other parameters: also a clean start.
    {
        Checkpoint writer(dir, "BuildModel", 1U, 2U);
        writer.mark(writer.unit_key("histogram"));
        writer.flush();
    }
    write_text(dir / "leftover.bin", "stale");
    {
        const Checkpoint other_params(dir, "BuildModel", 99U, 2U);
        EXPECT_FALSE(other_params.resumed());
        EXPECT_EQ(other_params.unit_count(), 0U);
        EXPECT_FALSE(fs::exists(dir / "leftover.bin"));
    }
    {
        Checkpoint writer(dir, "BuildModel", 99U, 2U);
        writer.mark("k");
        writer.flush();
    }
    EXPECT_FALSE(Checkpoint(dir, "BuildModel", 99U, 3U).resumed()) << "other inputs";
    {
        Checkpoint writer(dir, "BuildModel", 99U, 3U);
        writer.mark("k");
        writer.flush();
    }
    EXPECT_FALSE(Checkpoint(dir, "BuildDem", 99U, 3U).resumed()) << "other task";
}

TEST(Checkpoint, RoundTripAndFlushInterval) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("round");
    std::vector<std::string> keys;
    {
        Checkpoint writer(dir, "BuildDepthMaps", 5U, 6U);
        const std::size_t after_open = writer.flush_count();
        for (int i = 0; i < 70; ++i) {
            keys.push_back(writer.unit_key("camera:" + std::to_string(i)));
            writer.mark(keys.back(), i == 3 ? std::string("quote\" back\\slash\nline\ttab") : "");
        }
        // 70 marks, a write after every 32nd.
        EXPECT_EQ(writer.flush_count() - after_open, 2U);
        writer.flush();
    }
    Checkpoint reader(dir, "BuildDepthMaps", 5U, 6U);
    ASSERT_TRUE(reader.resumed());
    EXPECT_EQ(reader.unit_count(), 70U);
    for (const std::string& key : keys) {
        EXPECT_TRUE(reader.done(key));
    }
    EXPECT_EQ(reader.output(keys[3]), "quote\" back\\slash\nline\ttab");
    EXPECT_FALSE(reader.done(reader.unit_key("camera:70")));

    reader.forget(keys[0]);
    reader.flush();
    EXPECT_FALSE(Checkpoint(dir, "BuildDepthMaps", 5U, 6U).done(keys[0]));
    EXPECT_EQ(Checkpoint(dir, "BuildDepthMaps", 5U, 6U).unit_count(), 69U);
}

TEST(Checkpoint, FinishRemovesTheFile) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    const fs::path dir = path("finish");
    {
        Checkpoint cp(dir, "BuildDem", 1U, 1U);
        cp.mark("k");
        cp.flush();
        ASSERT_TRUE(fs::exists(cp.file_path()));
        cp.finish();
        EXPECT_FALSE(fs::exists(cp.file_path()));
    }
    EXPECT_FALSE(fs::exists(dir / "progress.json")) << "the destructor must not rewrite it";
}

TEST(Checkpoint, PersistentScratchSurvivesPurgeWhileResumable) {
    const TempTree tree;
    const auto path = [&tree](const std::string& name) { return tree.path(name); };
    // A resumable tree whose owner is long gone: the sweep keeps it while its progress file
    // is young, and removes it once the file is older than the keep time.
    const fs::path parent = path("parent");
    fs::path root;
    {
        ScratchDir scratch = ScratchDir::adopt(parent / "resume-BuildDem-0001");
        root = scratch.path();
    }
    ASSERT_TRUE(fs::exists(root)) << "an adopted tree outlives its object";
    {
        std::ofstream(root / "pid") << 2147483646LL << '\n';
        Checkpoint cp(root, "BuildDem", 1U, 1U);
        cp.mark("k");
        cp.flush();
    }
    const fs::file_time_type old = fs::file_time_type::clock::now() - std::chrono::hours(48);
    std::error_code ec;
    fs::last_write_time(root, old, ec);
    EXPECT_EQ(purge_stale_scratch(parent), 0U);
    EXPECT_TRUE(fs::exists(root));

    // Past the keep time the tree is stale like any other.
    fs::last_write_time(root / "progress.json", fs::file_time_type::clock::now() -
                                                    std::chrono::hours(24 * 10), ec);
    fs::last_write_time(root, old, ec);
    EXPECT_EQ(purge_stale_scratch(parent), 1U);
    EXPECT_FALSE(fs::exists(root));

    // discard() removes a kept tree at once.
    ScratchDir scratch = ScratchDir::adopt(parent / "discard-me");
    const fs::path discard_root = scratch.path();
    std::ofstream(discard_root / "a.bin") << "x";
    scratch.discard();
    EXPECT_FALSE(fs::exists(discard_root));
}


namespace {

// -- BuildModel: a ring of cameras around a sphere --------------------------------------------

constexpr double kSphereRadius = 0.4;

std::size_t sz(int v) { return static_cast<std::size_t>(v); }

/// A chunk of `count` cameras on a ring around a sphere at the origin, each with the exact depth
/// map of the sphere, and a lattice of tie points that only bounds the volume.
Document sphere_document(int count, int size, double focal) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    const Calibration calibration = Calibration::initial(CameraType::Frame, size, size, focal);
    Sensor sensor;
    sensor.type = CameraType::Frame;
    sensor.calibration = calibration;
    chunk.sensors().push_back(sensor);
    for (int c = 0; c < count; ++c) {
        const double angle = 6.283185307179586 * c / count;
        const double lift = (c % 3 - 1) * 0.8;
        const Eigen::Vector3d eye(3.0 * std::cos(angle), lift, 3.0 * std::sin(angle));
        const Eigen::Vector3d forward = (-eye).normalized();
        Eigen::Vector3d up(0.0, 1.0, 0.0);
        if (std::abs(forward.dot(up)) > 0.99) {
            up = Eigen::Vector3d(0.0, 0.0, 1.0);
        }
        const Eigen::Vector3d right = forward.cross(up).normalized();
        const Eigen::Vector3d down = forward.cross(right);
        Eigen::Matrix3d R;
        R.row(0) = right;
        R.row(1) = down;
        R.row(2) = forward;
        const Eigen::Vector3d t = -R * eye;

        Camera camera;
        camera.id = c;
        camera.sensor_id = 0;
        camera.enabled = true;
        Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
        pose.block<3, 3>(0, 0) = R;
        pose.block<3, 1>(0, 3) = t;
        camera.pose = pose;
        chunk.cameras().push_back(camera);

        DepthMap map;
        map.camera_id = c;
        map.width = size;
        map.height = size;
        map.depths.assign(sz(size) * sz(size), -1.0F);
        const Eigen::Matrix3d world_from_camera = R.transpose();
        for (int j = 0; j < size; ++j) {
            for (int i = 0; i < size; ++i) {
                const Eigen::Vector3d direction =
                    world_from_camera * calibration.unproject(Eigen::Vector2d(i + 0.5, j + 0.5));
                const double b = eye.dot(direction);
                const double disc = b * b - (eye.squaredNorm() - kSphereRadius * kSphereRadius);
                if (disc >= 0.0) {
                    const double hit = -b - std::sqrt(disc);
                    if (hit > 1e-9) {
                        map.depths[sz(j) * sz(size) + sz(i)] = static_cast<float>(hit);
                    }
                }
            }
        }
        chunk.depth_maps().push_back(std::move(map));
    }
    for (int i = 0; i < 7; ++i) {
        for (int j = 0; j < 7; ++j) {
            for (int l = 0; l < 7; ++l) {
                Track track;
                track.point = Eigen::Vector3d(-1.2 + 0.4 * i, -1.2 + 0.4 * j, -1.2 + 0.4 * l);
                chunk.tie_points().tracks.push_back(std::move(track));
            }
        }
    }
    return document;
}

Params model_params(bool resume) {
    Params params = make_params(builtin_registry().require("BuildModel"));
    params.set("volume_resolution", ParamValue{std::int64_t{48}});
    params.set("face_count", ParamValue{std::string("custom")});
    params.set("face_count_custom", ParamValue{std::int64_t{100000}});
    params.set("vertex_colors", ParamValue{false});
    params.set("vertex_confidence", ParamValue{false});
    params.set("out_of_core", ParamValue{std::string("on")});
    params.set("resume", ParamValue{resume});
    return params;
}

/// Cancel in the histogram phase (`fraction` below 0.2) or inside the sweeps (above 0.25).
void run_model_cancelled(Document& document, bool resume, double fraction) {
    CancelWhen cancel;
    cancel.when = [fraction](const std::string& stage, double value) {
        return stage == "build_volume" && value >= fraction;
    };
    Params params = model_params(resume);
    EXPECT_THROW(run_task(builtin_registry(), document, "BuildModel", params, cancel.progress()),
                 CancelledError);
}

const Mesh& run_model(Document& document, bool resume) {
    Params params = model_params(resume);
    run_task(builtin_registry(), document, "BuildModel", params);
    return *document.active_chunk()->models().back().data;
}

// -- BuildDem: a synthetic cloud with holes ---------------------------------------------------

constexpr int kDemTile = 32;

double surface_height(double x, double y) {
    return 3.0 + 0.05 * x + 0.02 * y + 0.4 * std::sin(0.2 * x);
}

/// A square cloud with an irregular outline, small holes and one hole wider than a tile.
void add_feature_cloud(Chunk& chunk, double extent, double spacing, int tile) {
    PointCloud& cloud = chunk.point_cloud();
    const double large_hole = 1.6 * static_cast<double>(tile) * spacing;
    const double small_hole = 0.4 * static_cast<double>(tile) * spacing;
    for (double x = 0.0; x <= extent + 1e-9; x += spacing) {
        for (double y = 0.0; y <= extent + 1e-9; y += spacing) {
            if (x < 0.25 * extent && y < 0.25 * extent) {
                continue;
            }
            const double dxs = x - 0.3 * extent;
            const double dys = y - 0.7 * extent;
            if (dxs * dxs + dys * dys < small_hole * small_hole) {
                continue;
            }
            const double dxl = x - 0.5 * extent;
            const double dyl = y - 0.5 * extent;
            if (dxl * dxl + dyl * dyl < large_hole * large_hole) {
                continue;
            }
            cloud.points.emplace_back(x, y, surface_height(x, y));
            cloud.confidence.push_back(
                static_cast<float>(0.5 + 1.5 * (x / extent) + 0.5 * (y / extent)));
        }
    }
}

elevation::DemOptions dem_options(bool resume, bool tgv, int tile = kDemTile,
                                  elevation::DemOptions::CheckpointWork* checkpoint_work = nullptr) {
    elevation::DemOptions options;
    options.source = "point_cloud";
    options.interpolation = "enabled";
    options.resolution = 1.0;
    options.tgv = tgv;
    options.out_of_core = "on";
    options.out_of_core_tile = tile;
    options.resume = resume;
    options.checkpoint_work = checkpoint_work;
    options.params_hash = 0xD3D3U;
    return options;
}

struct DemPixels {
    int width = 0;
    int height = 0;
    std::vector<float> values;
    std::vector<std::uint8_t> support;
};

DemPixels pixels_of(const Elevation& dem) {
    DemPixels out;
    out.width = dem.raster.grid.width;
    out.height = dem.raster.grid.height;
    out.values.resize(static_cast<std::size_t>(out.width) * static_cast<std::size_t>(out.height));
    dem.read_window(0, 0, out.width, out.height, out.values.data());
    out.support = dem.support;
    return out;
}

/// Bitwise equality (a nodata cell may be NaN, which never compares equal).
bool same_pixels(const DemPixels& a, const DemPixels& b) {
    return a.width == b.width && a.height == b.height && a.values.size() == b.values.size() &&
           std::memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float)) == 0 &&
           a.support == b.support;
}

Document dem_document(double extent = 400.0, int tile = kDemTile) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    add_feature_cloud(chunk, extent, 1.0, tile);
    return document;
}

// -- BuildOrthomosaic: nadir cameras over flat ground -----------------------------------------

void ground_colour(double x, double y, double gain, std::uint8_t* rgb) {
    const double r = 128.0 + 70.0 * std::sin(0.31 * x) * std::cos(0.23 * y) +
                     30.0 * std::sin(0.9 * x + 0.7 * y);
    const double g = 120.0 + 60.0 * std::sin(0.17 * (x + y)) + 40.0 * std::cos(0.41 * x - 0.29 * y);
    const double b = 110.0 + 55.0 * std::cos(0.13 * x) * std::sin(0.19 * y) + 35.0 * std::sin(0.6 * y);
    const double values[3] = {r, g, b};
    for (int c = 0; c < 3; ++c) {
        rgb[c] = static_cast<std::uint8_t>(std::clamp(values[c] * gain, 0.0, 255.0));
    }
}

/// A 4 x 3 grid of nadir cameras over a flat DEM, photographs rendered from a ground texture.
struct OrthoScene {
    Document document;
    Chunk* chunk = nullptr;
    fs::path dir;

    OrthoScene() {
        constexpr int kCols = 4;
        constexpr int kRows = 3;
        constexpr int kWidth = 480;
        constexpr int kHeight = 360;
        constexpr double kFocal = 500.0;
        constexpr double kCameraHeight = 60.0;
        constexpr double kSpacingX = 36.0;
        constexpr double kSpacingY = 28.0;
        constexpr double kExtentX = 120.0;
        constexpr double kExtentY = 90.0;
        constexpr double kCell = 0.5;
        dir = fs::path(platform::unique_temp_path("alphashape_checkpoint_ortho_", ""));
        std::error_code ec;
        fs::create_directories(dir, ec);
        chunk = &document.workspace().add_chunk("Chunk 1");
        document.set_active_chunk_id(chunk->id());

        Sensor sensor;
        sensor.label = "sensor";
        sensor.type = CameraType::Frame;
        sensor.width = kWidth;
        sensor.height = kHeight;
        sensor.calibration = Calibration::initial(CameraType::Frame, kWidth, kHeight, kFocal);
        chunk->sensors().push_back(sensor);

        const double x0 = -0.5 * kSpacingX * static_cast<double>(kCols - 1);
        const double y0 = -0.5 * kSpacingY * static_cast<double>(kRows - 1);
        int index = 0;
        for (int row = 0; row < kRows; ++row) {
            for (int col = 0; col < kCols; ++col, ++index) {
                const double gain = 0.80 + 0.07 * static_cast<double>((index * 5) % 6);
                const Eigen::Vector3d centre(x0 + col * kSpacingX, y0 + row * kSpacingY,
                                             kCameraHeight);
                add_camera("cam" + std::to_string(index), centre, gain, kWidth, kHeight, kFocal,
                           kCameraHeight);
            }
        }

        Elevation& dem = chunk->elevation();
        dem.raster.grid.origin_x = -0.5 * kExtentX;
        dem.raster.grid.origin_y = 0.5 * kExtentY;
        dem.raster.grid.pixel_size_x = kCell;
        dem.raster.grid.pixel_size_y = kCell;
        dem.raster.grid.width = static_cast<int>(std::ceil(kExtentX / kCell));
        dem.raster.grid.height = static_cast<int>(std::ceil(kExtentY / kCell));
        dem.raster.channels = 1;
        dem.raster.data.assign(static_cast<std::size_t>(dem.raster.grid.width) *
                                   static_cast<std::size_t>(dem.raster.grid.height),
                               0.0F);
        dem.nodata = -32767.0F;
        dem.source = "model";
    }
    ~OrthoScene() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
    OrthoScene(const OrthoScene&) = delete;
    OrthoScene& operator=(const OrthoScene&) = delete;

    void add_camera(const std::string& label, const Eigen::Vector3d& centre, double gain,
                    int width, int height, double focal, double camera_height) {
        Camera camera;
        camera.id = chunk->allocate_id();
        camera.sensor_id = 0;
        camera.label = label;
        camera.enabled = true;
        Eigen::Matrix3d R;
        R << 1.0, 0.0, 0.0,
             0.0, -1.0, 0.0,
             0.0, 0.0, -1.0;
        const Eigen::Vector3d t = -R * centre;
        camera.pose.block<3, 3>(0, 0) = R;
        camera.pose.block<3, 1>(0, 3) = t;
        chunk->cameras().push_back(camera);

        Image image(width, height, 3);
        for (int v = 0; v < height; ++v) {
            for (int u = 0; u < width; ++u) {
                const double rx = (static_cast<double>(u) + 0.5 - 0.5 * width) / focal;
                const double ry = (static_cast<double>(v) + 0.5 - 0.5 * height) / focal;
                const double x = centre.x() + rx * camera_height;
                const double y = centre.y() - ry * camera_height;
                std::uint8_t rgb[3];
                ground_colour(x, y, gain, rgb);
                for (int c = 0; c < 3; ++c) {
                    image.at(u, v, c) = rgb[c];
                }
            }
        }
        const std::string path = (dir / (label + ".png")).string();
        write_png(path, image);
        auto frame = std::make_shared<Frame>(path, image.width(), image.height());
        frame->set_id(chunk->allocate_id());
        frame->set_camera_id(camera.id);
        chunk->frames().push_back(frame);
    }
};

Params ortho_params(bool resume, double resolution = 0.15, std::int64_t band_rows = 192) {
    Params params = make_params(builtin_registry().require("BuildOrthomosaic"));
    params.set("resolution", ParamValue{resolution});
    params.set("color_correction", ParamValue{std::string("none")});
    params.set("refine_seamlines", ParamValue{false});
    params.set("out_of_core", ParamValue{std::string("on")});
    params.set("band_rows", ParamValue{band_rows});
    params.set("resume", ParamValue{resume});
    return params;
}

void run_ortho(OrthoScene& scene, bool resume, const Progress& progress = {}) {
    Params params = ortho_params(resume);
    run_task(builtin_registry(), scene.document, "BuildOrthomosaic", params, progress);
}

/// Cancel once `fraction` of the blocks are blended.
void run_ortho_cancelled(OrthoScene& scene, bool resume, double fraction) {
    CancelWhen cancel;
    cancel.when = [fraction](const std::string& stage, double value) {
        return stage == "blend" && value >= fraction;
    };
    Params params = ortho_params(resume);
    EXPECT_THROW(run_task(builtin_registry(), scene.document, "BuildOrthomosaic", params,
                          cancel.progress()),
                 CancelledError);
}

}  // namespace

TEST(Checkpoint, InterruptedMidStage) {
    // BuildDepthMaps cancelled with half of the cameras finished: the resumed run searches only
    // the other half (at most 60 % of the work), and the progress file recorded the finished ones.
    clear_resume_dirs();
    Document fresh = dense_fixture::aligned_document(dense_fixture::seq_files());
    reset_depth_map_search_count();
    run_depth(fresh, false);
    const std::uint64_t all_searches = depth_map_search_count();
    const std::size_t maps = fresh.active_chunk()->depth_maps().size();
    ASSERT_GE(maps, 4U);
    EXPECT_EQ(all_searches, maps);

    Document document = dense_fixture::aligned_document(dense_fixture::seq_files());
    reset_depth_map_search_count();
    run_depth_cancelled_after(document, true, maps / 2, maps);
    const std::uint64_t first = depth_map_search_count();
    ASSERT_EQ(first, maps / 2);
    ASSERT_EQ(interrupted_dirs("BuildDepthMaps"), 1U) << "a cancel must keep the resume folder";
    const std::string progress_text =
        read_text(resume_dirs("BuildDepthMaps").front() / "progress.json");
    EXPECT_GE(count_of(progress_text, "\"key\""), first)
        << "every camera the cancelled run finished must be recorded";

    reset_depth_map_search_count();
    run_depth(document, true);
    const std::uint64_t second = depth_map_search_count();
    std::printf("[checkpoint-resumed-work] %.3f\n",
                static_cast<double>(second) / static_cast<double>(all_searches));
    EXPECT_LE(static_cast<double>(second), 0.6 * static_cast<double>(all_searches))
        << "the resumed run repeated " << second << " of " << all_searches << " searches";
    EXPECT_EQ(first + second, all_searches) << "no camera searched twice, none skipped";
    EXPECT_EQ(document.active_chunk()->depth_maps().size(), maps);
    EXPECT_TRUE(resume_dirs("BuildDepthMaps").empty()) << "a finished run removes its folder";
}

TEST(Checkpoint, ResumedEqualsFresh) {
    clear_resume_dirs();

    // BuildDepthMaps: per camera.
    {
        Document fresh = dense_fixture::aligned_document(dense_fixture::seq_files(4));
        run_depth(fresh, false);
        const std::size_t maps = fresh.active_chunk()->depth_maps().size();
        ASSERT_GE(maps, 2U);
        Document interrupted = dense_fixture::aligned_document(dense_fixture::seq_files(4));
        run_depth_cancelled_after(interrupted, true, maps / 2, maps);
        run_depth(interrupted, true);
        EXPECT_TRUE(same_maps(fresh.active_chunk()->depth_maps(),
                              interrupted.active_chunk()->depth_maps()))
            << "BuildDepthMaps: the resumed maps differ from an uninterrupted run";
    }

    // BuildModel (out of core): cancelled in the histogram phase, then inside the sweeps.
    {
        // Count the sweeps a run reports (build_volume above 0.25, the sweep share).
        const auto run_counted = [](Document& document, bool resume) {
            std::uint64_t sweeps = 0;
            Progress progress;
            progress.report = [&sweeps](const std::string& stage, double fraction) {
                if (stage == "build_volume" && fraction > 0.25) {
                    ++sweeps;
                }
            };
            Params params = model_params(resume);
            run_task(builtin_registry(), document, "BuildModel", params, progress);
            return sweeps;
        };
        Document fresh = sphere_document(8, 128, 160.0);
        const std::uint64_t all_sweeps = run_counted(fresh, false);
        const Mesh& expected = *fresh.active_chunk()->models().back().data;
        ASSERT_FALSE(expected.faces.empty());
        ASSERT_GT(all_sweeps, 0U);

        Document interrupted = sphere_document(8, 128, 160.0);
        // Cancel early in the histogram (its pass 1 reports 0.05 of build_volume at 4/8
        // cameras), so the run really stops before the histogram is complete.
        run_model_cancelled(interrupted, true, 0.04);
        EXPECT_EQ(interrupted_dirs("BuildModel"), 1U);
        {
            const fs::path dir = resume_dirs("BuildModel").front();
            Params params = model_params(true);
            Checkpoint probe(dir, "BuildModel", params_fingerprint(params),
                             chunk_input_hash(*interrupted.active_chunk()));
            ASSERT_TRUE(probe.resumed());
            EXPECT_FALSE(probe.done(probe.unit_key("histogram")))
                << "the cancel must land inside the histogram, before it is recorded as done";
            EXPECT_EQ(probe.unit_count(), 0U) << "nothing was finished in the histogram";
        }
        run_model_cancelled(interrupted, true, 0.6);
        EXPECT_EQ(interrupted_dirs("BuildModel"), 1U);
        const std::uint64_t resumed_sweeps = run_counted(interrupted, true);
        const Mesh& resumed = *interrupted.active_chunk()->models().back().data;
        EXPECT_TRUE(resumed == expected) << "BuildModel: the resumed mesh differs";
        EXPECT_GT(resumed_sweeps, 0U);
        EXPECT_LT(resumed_sweeps, all_sweeps)
            << "the resumed run repeated all " << all_sweeps << " sweeps instead of skipping";
    }

    // BuildDem (out of core): cancelled during the aggregation, then during the hole fill.
    {
        Document document = dem_document();
        const Chunk& chunk = *document.active_chunk();
        const Elevation fresh = elevation::build_dem(chunk, dem_options(false, true));
        ASSERT_TRUE(fresh.store_backed());
        const DemPixels expected = pixels_of(fresh);

        // How many times a resumable build asks whether to stop.
        std::size_t polls = 0;
        elevation::DemOptions counting = dem_options(true, true);
        counting.cancelled = [&polls]() {
            ++polls;
            return false;
        };
        {
            const Elevation counted = elevation::build_dem(chunk, counting);
            EXPECT_TRUE(same_pixels(pixels_of(counted), expected))
                << "BuildDem: a resumable run that is not interrupted differs";
        }
        ASSERT_GE(polls, 20U);
        EXPECT_TRUE(resume_dirs("BuildDem").empty()) << "the counted DEM is gone, and with it its folder";

        for (const std::size_t stop_after : {polls / 4, (polls * 3) / 4}) {
            std::size_t calls = 0;
            elevation::DemOptions cancelling = dem_options(true, true);
            cancelling.cancelled = [&calls, stop_after]() { return ++calls > stop_after; };
            EXPECT_THROW(elevation::build_dem(chunk, cancelling), CancelledError);
            EXPECT_EQ(interrupted_dirs("BuildDem"), 1U);
            const Elevation resumed = elevation::build_dem(chunk, dem_options(true, true));
            EXPECT_TRUE(same_pixels(pixels_of(resumed), expected))
                << "BuildDem: resumed after " << stop_after << " of " << polls << " polls";
            EXPECT_EQ(interrupted_dirs("BuildDem"), 0U);
        }
    }

    // BuildOrthomosaic (out of core): cancelled partway through the block loop.
    {
        OrthoScene scene;
        run_ortho(scene, false);
        const OrthoBlockRunStats fresh_stats = last_orthomosaic_block_stats();
        ASSERT_GT(fresh_stats.blocks_total, 1U);
        EXPECT_EQ(fresh_stats.blocks_processed, fresh_stats.blocks_total);
        const Orthomosaic& expected = *scene.chunk->orthomosaics().back().data;
        ASSERT_TRUE(expected.store_backed());
        const GeoRaster<std::uint8_t> expected_pixels = expected.materialise();

        run_ortho_cancelled(scene, true, 0.35);
        EXPECT_EQ(interrupted_dirs("BuildOrthomosaic"), 1U);
        run_ortho(scene, true);
        const OrthoBlockRunStats resumed_stats = last_orthomosaic_block_stats();
        const Orthomosaic& resumed = *scene.chunk->orthomosaics().back().data;
        ASSERT_TRUE(resumed.store_backed());
        EXPECT_EQ(resumed.materialise().data, expected_pixels.data)
            << "BuildOrthomosaic: the resumed pixels differ";
        EXPECT_TRUE(resumed.labels == expected.labels)
            << "BuildOrthomosaic: the resumed seam labels differ";
        EXPECT_GT(resumed_stats.blocks_resumed, 0U)
            << "the resumed run must skip the blocks the cancelled run finished";
        EXPECT_LT(resumed_stats.blocks_processed, fresh_stats.blocks_processed)
            << "the resumed run processed every block again";
        EXPECT_EQ(resumed_stats.blocks_processed + resumed_stats.blocks_reused,
                  resumed_stats.blocks_total);
    }
}

TEST(Checkpoint, ResumedWithDifferentMemoryLimitMatchesFresh) {
    clear_resume_dirs();
    // A 1600x1200 output over the 12-camera scene. At a 470 MB limit the plan
    // picks 512-cell blocks; at 360 MB it picks 256. A resumable build cancelled
    // after a few blocks and resumed under the smaller limit must stay on the
    // block and store-tile layout its store was written with, not read finished
    // tiles under a different grid, and finish byte-identical to a fresh
    // uninterrupted build of the same layout.
    constexpr double kResolution = 0.075;
    const auto print_plan_lines = [](const std::vector<std::string>& lines) {
        for (const std::string& line : lines) {
            if (line.find("blocks of ") != std::string::npos ||
                line.find("resuming") != std::string::npos ||
                line.find("checkpoint") != std::string::npos) {
                std::cout << "[checkpoint-ortho-limit] " << line << "\n";
            }
        }
    };
    OrthoScene scene;
    const auto build_captured = [&scene](bool resume, const std::string& limit_mb,
                                        const Progress& progress,
                                        std::vector<std::string>& lines) {
        ScopedMemoryLimit limit(limit_mb);
        ScopedLogSink sink(LogLevel::Info, [&lines](LogLevel, const std::string& message) {
            lines.push_back(message);
        });
        Params params = ortho_params(resume, kResolution, 0);
        run_task(builtin_registry(), scene.document, "BuildOrthomosaic", params, progress);
    };

    // Fresh reference at the larger limit (512-cell blocks).
    std::vector<std::string> fresh_lines;
    build_captured(false, "470", Progress{}, fresh_lines);
    print_plan_lines(fresh_lines);
    const std::size_t fresh_assets = scene.chunk->orthomosaics().size();
    ASSERT_EQ(fresh_assets, 1U);
    const Orthomosaic& fresh = *scene.chunk->orthomosaics().back().data;
    ASSERT_TRUE(fresh.store_backed());
    const std::vector<std::uint8_t> expected_pixels = fresh.materialise().data;
    const auto expected_labels = fresh.labels;

    // Interrupt the resumable run partway through the block loop.
    std::vector<std::string> cancel_lines;
    CancelWhen cancel;
    cancel.when = [](const std::string& stage, double value) {
        return stage == "blend" && value >= 0.35;
    };
    EXPECT_THROW(build_captured(true, "470", cancel.progress(), cancel_lines), CancelledError);
    print_plan_lines(cancel_lines);
    ASSERT_EQ(interrupted_dirs("BuildOrthomosaic"), 1U);

    // Resume under a limit whose own plan would pick a smaller block side.
    std::vector<std::string> resume_lines;
    build_captured(true, "360", Progress{}, resume_lines);
    print_plan_lines(resume_lines);
    const OrthoBlockRunStats stats = last_orthomosaic_block_stats();
    std::cout << "[checkpoint-ortho-limit] resumed blocks total " << stats.blocks_total
              << ", processed " << stats.blocks_processed << ", reused " << stats.blocks_reused
              << ", resumed " << stats.blocks_resumed << "\n";
    ASSERT_EQ(scene.chunk->orthomosaics().size(), fresh_assets + 1U);
    const Orthomosaic& resumed = *scene.chunk->orthomosaics().back().data;
    ASSERT_TRUE(resumed.store_backed());
    EXPECT_EQ(resumed.materialise().data, expected_pixels)
        << "the resumed build differs from a fresh uninterrupted build";
    EXPECT_TRUE(resumed.labels == expected_labels)
        << "the resumed seam labels differ from a fresh uninterrupted build";
    EXPECT_GT(stats.blocks_resumed, 0U) << "the smaller limit must not throw the resume away";
    EXPECT_EQ(interrupted_dirs("BuildOrthomosaic"), 0U);
}

TEST(Checkpoint, CliTimeBudgetSavesResumable) {
    // The CLI cancellation flags end to end: a tiny --time-budget cancels
    // BuildDepthMaps, --save-on-cancel saves the project and exits 3, and a
    // second run with resume on finishes to the same maps as an uninterrupted
    // run. Without --save-on-cancel the same cancellation exits 1 as before.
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

    const TempTree tree;
    Document aligned = dense_fixture::aligned_document(dense_fixture::seq_files(4));
    const fs::path fresh = tree.path("fresh.psx");
    const fs::path cut = tree.path("cut.psx");
    const fs::path plain = tree.path("plain.psx");
    aligned.save(fresh.string());
    aligned.save(cut.string());
    aligned.save(plain.string());

    const auto run = [&cli](const fs::path& project, const std::vector<std::string>& extra) {
        std::vector<std::string> argv{cli,
                                      "--project",
                                      project.string(),
                                      "--task",
                                      "BuildDepthMaps",
                                      "--set",
                                      "downscale=8",
                                      "--set",
                                      "filter_mode=mild",
                                      "--set",
                                      "resume=true"};
        argv.insert(argv.end(), extra.begin(), extra.end());
        return platform::run_process_capture(argv);
    };

    // Uninterrupted reference run.
    const platform::ProcessResult reference = run(fresh, {});
    ASSERT_EQ(reference.exit_code, 0) << reference.output;

    // Budget expires immediately: the task is cancelled, the project is saved
    // and the exit code is 3 (partial, resumable).
    const platform::ProcessResult partial =
        run(cut, {"--time-budget", "0.000001", "--save-on-cancel"});
    ASSERT_EQ(partial.exit_code, 3) << partial.output;
    EXPECT_TRUE(fs::exists(cut));
    const fs::path scratch = tree.path("cut.files/scratch");
    bool has_resume_folder = false;
    for (fs::directory_iterator it(scratch, ec), end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename().string().rfind("resume-BuildDepthMaps-", 0) == 0 &&
            fs::exists(it->path() / "progress.json")) {
            has_resume_folder = true;
        }
    }
    EXPECT_TRUE(has_resume_folder) << "a cancelled resumable run must keep its resume folder";

    // Resume to completion; the result must equal the uninterrupted run.
    const platform::ProcessResult resumed = run(cut, {});
    ASSERT_EQ(resumed.exit_code, 0) << resumed.output;
    const std::shared_ptr<Document> expected = ProjectIO::load(fresh.string());
    const std::shared_ptr<Document> actual = ProjectIO::load(cut.string());
    ASSERT_NE(expected, nullptr);
    ASSERT_NE(actual, nullptr);
    ASSERT_FALSE(actual->active_chunk()->depth_maps().empty());
    EXPECT_TRUE(same_maps(expected->active_chunk()->depth_maps(),
                          actual->active_chunk()->depth_maps()))
        << "the resumed CLI run's maps differ from an uninterrupted run";

    // Default behaviour stays: without --save-on-cancel a cancellation exits 1.
    const platform::ProcessResult unsaved = run(plain, {"--time-budget", "0.000001"});
    EXPECT_EQ(unsaved.exit_code, 1) << unsaved.output;
}

TEST(Checkpoint, NoScratchLeak) {
    clear_resume_dirs();

    // BuildDepthMaps and BuildModel keep nothing once they succeed.
    {
        Document document = dense_fixture::aligned_document(dense_fixture::seq_files(4));
        run_depth_cancelled_after(document, true, 1, 2);
        EXPECT_EQ(interrupted_dirs("BuildDepthMaps"), 1U);
        run_depth(document, true);
        EXPECT_TRUE(resume_dirs("BuildDepthMaps").empty());
    }
    {
        Document document = sphere_document(8, 128, 160.0);
        run_model_cancelled(document, true, 0.6);
        EXPECT_EQ(interrupted_dirs("BuildModel"), 1U);
        run_model(document, true);
        EXPECT_TRUE(resume_dirs("BuildModel").empty());
    }

    // BuildDem: the folder becomes the DEM's own store, with no progress file, and goes with it.
    {
        Document document = dem_document();
        const Chunk& chunk = *document.active_chunk();
        std::size_t calls = 0;
        elevation::DemOptions cancelling = dem_options(true, false);
        cancelling.cancelled = [&calls]() { return ++calls > 10U; };
        EXPECT_THROW(elevation::build_dem(chunk, cancelling), CancelledError);
        EXPECT_EQ(interrupted_dirs("BuildDem"), 1U);
        {
            const Elevation dem = elevation::build_dem(chunk, dem_options(true, false));
            EXPECT_EQ(interrupted_dirs("BuildDem"), 0U);
            EXPECT_EQ(resume_dirs("BuildDem").size(), 1U) << "the store of the live DEM";
        }
        EXPECT_TRUE(resume_dirs("BuildDem").empty());
    }

    // BuildOrthomosaic: the same.
    {
        OrthoScene scene;
        run_ortho_cancelled(scene, true, 0.35);
        EXPECT_EQ(interrupted_dirs("BuildOrthomosaic"), 1U);
        run_ortho(scene, true);
        EXPECT_EQ(interrupted_dirs("BuildOrthomosaic"), 0U);
        EXPECT_EQ(resume_dirs("BuildOrthomosaic").size(), 1U) << "the store of the live product";
        EXPECT_FALSE(fs::exists(resume_dirs("BuildOrthomosaic").front() / "labels.bin"));
    }
    EXPECT_TRUE(resume_dirs("BuildOrthomosaic").empty());
}

TEST(Checkpoint, OverheadSmall) {
    // The cost of recording progress must not grow with the number of items a build
    // processes: a Checkpoint writes its progress file after every kFlushInterval marks
    // and at stage boundaries (see common/tasks/checkpoint.hpp), never per item. On a
    // 1200 x 1200 grid of 128-cell tiles (the size of the tiled-DEM tests, where a tile
    // takes real time) that is a deterministic handful of small writes, so the test
    // asserts the write count and total bytes directly. A flush per tile or per mark
    // would multiply both by an order of magnitude. The claimed overhead "resume costs
    // at most 5% of the build" is asserted on the Checkpoint's own steady-clock work
    // (its constructor, hashing, marks, flushes and finish, plus the resume-folder
    // lookup and input hash on the build path) against the same resume-on build's
    // wall-clock time, so it needs no comparison of two multi-second runs. The resume-on
    // against off wall-clock ratio is printed as a diagnostic only: on shared CI runners
    // it is timing-sensitive even with alternating pairs.
    constexpr int kTile = 128;
    constexpr double kExtent = 1200.0;
    constexpr std::size_t kTilesPerSide = 10;  // ceil(1200 / 128)
    constexpr std::size_t kTiles = kTilesPerSide * kTilesPerSide;
    clear_resume_dirs();
    Document document = dem_document(kExtent, kTile);
    const Chunk& chunk = *document.active_chunk();
    elevation::DemOptions::CheckpointWork work;
    const auto seconds_of = [&chunk](bool resume,
                                     elevation::DemOptions::CheckpointWork* stats) {
        const auto started = std::chrono::steady_clock::now();
        const Elevation dem =
            elevation::build_dem(chunk, dem_options(resume, false, kTile, stats));
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    };
    seconds_of(false, nullptr);  // warm the caches and the allocator
    double off = 1.0e30;
    double on = 1.0e30;
    double checkpoint_seconds = 1.0e30;
    for (int pair = 0; pair < 2; ++pair) {
        double off_seconds = 0.0;
        double on_seconds = 0.0;
        elevation::DemOptions::CheckpointWork pair_work;
        if (pair % 2 == 0) {
            off_seconds = seconds_of(false, nullptr);
            on_seconds = seconds_of(true, &pair_work);
        } else {
            on_seconds = seconds_of(true, &pair_work);
            off_seconds = seconds_of(false, nullptr);
        }
        off = std::min(off, off_seconds);
        on = std::min(on, on_seconds);
        if (pair_work.seconds < checkpoint_seconds) {
            checkpoint_seconds = pair_work.seconds;
            work = pair_work;
        }
    }
    std::printf("[checkpoint-overhead] %.2f\n", 100.0 * (on - off) / off);
    std::printf("[checkpoint-overhead-seconds] off=%.3f on=%.3f\n", off, on);
    std::printf("[checkpoint-progress] writes=%zu bytes=%llu\n", work.writes,
                static_cast<unsigned long long>(work.bytes));
    std::printf("[checkpoint-work] seconds=%.6f build=%.3f percent=%.4f\n",
                work.seconds, on, 100.0 * work.seconds / on);
    // Both tile stages (aggregation and hole filling) record each tile once, so
    // automatic flushes are at most (2 * kTiles) / kFlushInterval; the constructor and
    // stage boundaries add a small constant. A flush per tile or per mark would be 100
    // or 200+ writes.
    const std::size_t automatic_writes =
        (2U * kTiles + Checkpoint::kFlushInterval - 1U) / Checkpoint::kFlushInterval;
    const std::size_t stage_writes = 8U;
    EXPECT_GT(work.writes, 0U) << "the resumable run must record progress";
    EXPECT_LE(work.writes, automatic_writes + stage_writes);
    // Each progress entry is a 16-hex key and a small output (tens of bytes), so the
    // serialised file stays a few KiB; the bound sits well above the measured total and
    // far below writing tile data or rewriting a full file per item.
    EXPECT_LE(work.bytes, 128U * 1024U);
#if !defined(ALPHASHAPE_SANITIZED_BUILD)
    EXPECT_LE(work.seconds, 0.05 * on)
        << "checkpoint work took " << work.seconds << " s of the " << on << " s build";
#endif
}

}  // namespace alphashape
