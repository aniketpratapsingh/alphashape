// WP-15.4: GenerateMasks (alpha / file / background / model), the alpha-preserving
// decode and the perspective z-buffer behind the model mode.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <utility>
#include <map>
#include <random>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "base/utils/portable_rng.hpp"
#include "common/algorithm/mask/generate_masks_task.hpp"
#include "common/algorithm/mask/mask_ops.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/tasks/registry.hpp"
#include "defocus_scene.hpp"
#include "image/image.hpp"
#include "image/io/image_io.hpp"
#include "image/io/image_io_rgba.hpp"
#include "model/camera/calibration.hpp"
#include "model/mesh/mesh.hpp"
#include "model/mesh/render_depth.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

// -- scratch files -----------------------------------------------------------

class Scratch {
public:
    Scratch() {
        dir_ = fs::path(platform::unique_temp_path("alphashape_genmask_", ""));
        std::error_code error;
        fs::create_directories(dir_, error);
    }
    ~Scratch() {
        std::error_code error;
        fs::remove_all(dir_, error);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::string file(const std::string& name) const { return (dir_ / name).string(); }
    const fs::path& dir() const { return dir_; }

private:
    fs::path dir_;
};

// -- a tiny RGBA PNG writer (stored deflate blocks) --------------------------

std::uint32_t crc32_of(const std::uint8_t* data, std::size_t size, std::uint32_t crc = 0) {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t n = 0; n < 256; ++n) {
            std::uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) != 0U ? 0xEDB88320U ^ (c >> 1) : c >> 1;
            }
            t[n] = c;
        }
        return t;
    }();
    std::uint32_t c = crc ^ 0xFFFFFFFFU;
    for (std::size_t i = 0; i < size; ++i) {
        c = table[(c ^ data[i]) & 0xFFU] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFU;
}

void put32(std::vector<std::uint8_t>& out, std::uint32_t v) {
    out.push_back(static_cast<std::uint8_t>(v >> 24));
    out.push_back(static_cast<std::uint8_t>(v >> 16));
    out.push_back(static_cast<std::uint8_t>(v >> 8));
    out.push_back(static_cast<std::uint8_t>(v));
}

void put_chunk(std::vector<std::uint8_t>& out, const char* type,
               const std::vector<std::uint8_t>& body) {
    put32(out, static_cast<std::uint32_t>(body.size()));
    std::vector<std::uint8_t> typed(type, type + 4);
    typed.insert(typed.end(), body.begin(), body.end());
    out.insert(out.end(), typed.begin(), typed.end());
    put32(out, crc32_of(typed.data(), typed.size()));
}

std::vector<std::uint8_t> encode_rgba_png(int width, int height,
                                          const std::vector<std::uint8_t>& rgba) {
    std::vector<std::uint8_t> raw;
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);  // filter: none
        const auto* row = &rgba[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) * 4U];
        raw.insert(raw.end(), row, row + static_cast<std::size_t>(width) * 4U);
    }
    std::vector<std::uint8_t> z = {0x78, 0x01};
    std::size_t pos = 0;
    do {
        const std::size_t n = std::min<std::size_t>(65535, raw.size() - pos);
        z.push_back(pos + n == raw.size() ? 1 : 0);
        z.push_back(static_cast<std::uint8_t>(n & 0xFFU));
        z.push_back(static_cast<std::uint8_t>(n >> 8));
        z.push_back(static_cast<std::uint8_t>(~n & 0xFFU));
        z.push_back(static_cast<std::uint8_t>((~n >> 8) & 0xFFU));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(pos),
                 raw.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
    } while (pos < raw.size());
    std::uint32_t a = 1;
    std::uint32_t b = 0;
    for (const std::uint8_t byte : raw) {
        a = (a + byte) % 65521U;
        b = (b + a) % 65521U;
    }
    put32(z, (b << 16) | a);

    std::vector<std::uint8_t> png = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    std::vector<std::uint8_t> ihdr;
    put32(ihdr, static_cast<std::uint32_t>(width));
    put32(ihdr, static_cast<std::uint32_t>(height));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
    put_chunk(png, "IHDR", ihdr);
    put_chunk(png, "IDAT", z);
    put_chunk(png, "IEND", {});
    return png;
}

void write_bytes(const std::string& path, const std::vector<std::uint8_t>& bytes) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    ASSERT_NE(f, nullptr);
    std::fwrite(bytes.data(), 1, bytes.size(), f);
    std::fclose(f);
}

// -- documents ---------------------------------------------------------------

/// A chunk with one sensor (w x h, f pixels) and `labels.size()` cameras whose
/// frames point at `<dir>/<label>.png`. Cameras are aligned (enabled).
Chunk& make_chunk(Document& document, const Scratch& scratch, int w, int h, double f,
                  const std::vector<std::string>& labels) {
    Chunk& chunk = document.workspace().add_chunk("c");
    document.set_active_chunk_id(chunk.id());
    Sensor sensor;
    sensor.label = "sensor";
    sensor.width = w;
    sensor.height = h;
    sensor.focal_length_mm = 35.0;
    sensor.calibration = Calibration::initial(CameraType::Frame, w, h, f);
    chunk.sensors().push_back(sensor);
    int id = 0;
    for (const std::string& label : labels) {
        Camera camera;
        camera.id = id;
        camera.sensor_id = 0;
        camera.label = label;
        camera.enabled = true;
        camera.pose = Transform::Identity();
        chunk.cameras().push_back(camera);
        auto frame = std::make_shared<Frame>(scratch.file(label + ".png"), w, h);
        frame->set_id(id);
        frame->set_camera_id(id);
        chunk.frames().push_back(std::move(frame));
        ++id;
    }
    return chunk;
}

void run_generate(Document& document, const std::map<std::string, std::string>& strings,
                  const std::map<std::string, std::int64_t>& ints = {},
                  const std::map<std::string, bool>& bools = {},
                  const std::map<std::string, double>& floats = {},
                  const std::vector<std::string>& cameras = {}) {
    Params params = make_params(builtin_registry().require("GenerateMasks"));
    for (const auto& [key, value] : strings) params.set(key, value);
    for (const auto& [key, value] : ints) params.set(key, value);
    for (const auto& [key, value] : bools) params.set(key, value);
    for (const auto& [key, value] : floats) params.set(key, value);
    if (!cameras.empty()) params.set("cameras", cameras);
    run_task(builtin_registry(), document, "GenerateMasks", params);
}

double iou(const Mask& a, const Mask& b) {
    std::size_t inter = 0;
    std::size_t uni = 0;
    for (std::size_t i = 0; i < a.data.size(); ++i) {
        const bool x = mask_byte_set(a.data[i]);
        const bool y = mask_byte_set(b.data[i]);
        inter += (x && y) ? 1U : 0U;
        uni += (x || y) ? 1U : 0U;
    }
    return uni == 0 ? 1.0 : static_cast<double>(inter) / static_cast<double>(uni);
}

std::uint8_t at(const Mask& m, int x, int y) {
    return m.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(m.width) +
                  static_cast<std::size_t>(x)];
}

// -- a sphere mesh -----------------------------------------------------------

Mesh make_sphere(const Eigen::Vector3d& centre, double radius, int subdivisions) {
    Mesh mesh;
    const double g = (1.0 + std::sqrt(5.0)) / 2.0;
    const std::vector<Eigen::Vector3d> base = {
        {-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0}, {0, -1, g}, {0, 1, g},
        {0, -1, -g}, {0, 1, -g}, {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
    for (const auto& v : base) mesh.vertices.push_back(v.normalized());
    std::vector<Eigen::Vector3i> faces = {
        {0, 11, 5}, {0, 5, 1}, {0, 1, 7}, {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
        {11, 10, 2}, {10, 7, 6}, {7, 1, 8}, {3, 9, 4}, {3, 4, 2}, {3, 2, 6}, {3, 6, 8},
        {3, 8, 9}, {4, 9, 5}, {2, 4, 11}, {6, 2, 10}, {8, 6, 7}, {9, 8, 1}};
    for (int level = 0; level < subdivisions; ++level) {
        std::map<std::pair<int, int>, int> cache;
        const auto midpoint = [&](int a, int b) {
            const auto key = std::make_pair(std::min(a, b), std::max(a, b));
            const auto it = cache.find(key);
            if (it != cache.end()) return it->second;
            const Eigen::Vector3d m =
                (mesh.vertices[static_cast<std::size_t>(a)] +
                 mesh.vertices[static_cast<std::size_t>(b)]).normalized();
            mesh.vertices.push_back(m);
            const int index = static_cast<int>(mesh.vertices.size()) - 1;
            cache[key] = index;
            return index;
        };
        std::vector<Eigen::Vector3i> next;
        for (const auto& f : faces) {
            const int ab = midpoint(f[0], f[1]);
            const int bc = midpoint(f[1], f[2]);
            const int ca = midpoint(f[2], f[0]);
            next.emplace_back(f[0], ab, ca);
            next.emplace_back(f[1], bc, ab);
            next.emplace_back(f[2], ca, bc);
            next.emplace_back(ab, bc, ca);
        }
        faces = std::move(next);
    }
    // Wind every face CCW seen from outside.
    for (auto& f : faces) {
        const Eigen::Vector3d& a = mesh.vertices[static_cast<std::size_t>(f[0])];
        const Eigen::Vector3d& b = mesh.vertices[static_cast<std::size_t>(f[1])];
        const Eigen::Vector3d& c = mesh.vertices[static_cast<std::size_t>(f[2])];
        const Eigen::Vector3d e1 = b - a;
        const Eigen::Vector3d e2 = c - a;
        const Eigen::Vector3d centroid = a + b + c;
        if (e1.cross(e2).dot(centroid) < 0.0) std::swap(f[1], f[2]);
    }
    for (auto& v : mesh.vertices) v = centre + radius * v;
    mesh.faces = std::move(faces);
    return mesh;
}

}  // namespace

// -- render_depth ------------------------------------------------------------

TEST(RenderDepth, SphereDepthAccuracy) {
    const Eigen::Vector3d centre(0.0, 0.0, 5.0);
    const double radius = 1.0;
    const Mesh mesh = make_sphere(centre, radius, 4);
    const int w = 320;
    const int h = 240;
    const Calibration cal = Calibration::initial(CameraType::Frame, w, h, 400.0);
    const GeoRaster<float> depth =
        render_depth(mesh, cal, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), w, h);
    ASSERT_EQ(depth.grid.width, w);
    ASSERT_EQ(depth.grid.height, h);

    int compared = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const Eigen::Vector3d ray =
                cal.unproject(Eigen::Vector2d(x + 0.5, y + 0.5)).normalized();
            const double along = centre.dot(ray);
            const double disc = along * along - centre.squaredNorm() + radius * radius;
            const float rendered = depth.at(x, y);
            if (disc < 0.02) {
                continue;  // outside, or within a hair of the rim
            }
            const double s = along - std::sqrt(disc);
            const double expected = s * ray.z();
            ASSERT_GT(rendered, 0.0F) << x << "," << y;
            EXPECT_NEAR(static_cast<double>(rendered), expected, 0.005 * expected) << x << "," << y;
            ++compared;
        }
    }
    EXPECT_GT(compared, 15000);
    // Far outside the silhouette nothing is rendered.
    EXPECT_EQ(depth.at(2, 2), 0.0F);

    // Behind the camera or facing away: nothing; an empty mesh is all background.
    Mesh behind = make_sphere(Eigen::Vector3d(0, 0, -5), 1.0, 2);
    const GeoRaster<float> none =
        render_depth(behind, cal, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), w, h);
    EXPECT_TRUE(std::all_of(none.data.begin(), none.data.end(), [](float v) { return v == 0.0F; }));
    EXPECT_THROW(render_depth(mesh, cal, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 0, h),
                 ValueError);
}

TEST(RenderDepth, NearestSurfaceWinsAndOutputScales) {
    // Two spheres on the same ray: the nearer one hides the farther.
    Mesh front = make_sphere(Eigen::Vector3d(0, 0, 4), 0.5, 3);
    const Mesh back = make_sphere(Eigen::Vector3d(0, 0, 8), 2.0, 3);
    const std::size_t offset = front.vertices.size();
    front.vertices.insert(front.vertices.end(), back.vertices.begin(), back.vertices.end());
    for (const auto& f : back.faces) {
        front.faces.emplace_back(f[0] + static_cast<int>(offset), f[1] + static_cast<int>(offset),
                                 f[2] + static_cast<int>(offset));
    }
    const Calibration cal = Calibration::initial(CameraType::Frame, 200, 200, 300.0);
    // Render at half size: the field of view is preserved.
    const GeoRaster<float> depth =
        render_depth(front, cal, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), 100, 100);
    EXPECT_NEAR(static_cast<double>(depth.at(50, 50)), 3.5, 0.01);
    // A pixel (X/Z about 0.2) that only the far sphere covers.
    EXPECT_GT(depth.at(80, 50), 5.0F);
    EXPECT_LT(depth.at(80, 50), 8.0F);
}

TEST(RenderDepth, SphereAreaAndMask) {
    const Eigen::Vector3d centre(0.0, 0.0, 5.0);
    const Mesh mesh = make_sphere(centre, 1.0, 4);
    const Calibration cal = Calibration::initial(CameraType::Frame, 320, 240, 400.0);
    const GeoRaster<std::uint8_t> m = render_mask(mesh, cal, Eigen::Matrix3d::Identity(),
                                                  Eigen::Vector3d::Zero(), 320, 240);
    std::size_t area = 0;
    for (const std::uint8_t v : m.data) area += v == 255 ? 1U : 0U;
    // On-axis sphere: a circle of radius f * r / sqrt(d^2 - r^2).
    const double pr = 400.0 * 1.0 / std::sqrt(25.0 - 1.0);
    const double expected = 3.14159265358979323846 * pr * pr;
    EXPECT_NEAR(static_cast<double>(area), expected, 0.01 * expected);
}

// -- masks -------------------------------------------------------------------

TEST(Masks, FromAlphaExact) {
    Scratch scratch;
    const int w = 64;
    const int h = 48;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U);
    Mask truth;
    truth.width = w;
    truth.height = h;
    truth.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0);
    std::mt19937 engine(7U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double dx = x - 30.0;
            const double dy = y - 22.0;
            const bool inside = dx * dx + dy * dy < 18.0 * 18.0;
            // Soft values around the 128 threshold on the rim, random elsewhere.
            std::uint8_t alpha = inside ? 255 : 0;
            if (std::abs(dx * dx + dy * dy - 324.0) < 40.0) {
                alpha = static_cast<std::uint8_t>(rng::unit_interval(engine) * 255.0);
            }
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                                  static_cast<std::size_t>(x);
            rgba[i * 4 + 0] = static_cast<std::uint8_t>(x * 3);
            rgba[i * 4 + 1] = static_cast<std::uint8_t>(y * 5);
            rgba[i * 4 + 2] = 90;
            rgba[i * 4 + 3] = alpha;
            truth.data[i] = alpha >= 128 ? 255 : 0;
        }
    }
    Document document;
    Chunk& chunk = make_chunk(document, scratch, w, h, 60.0, {"a", "opaque"});
    write_bytes(scratch.file("a.png"), encode_rgba_png(w, h, rgba));
    // The second camera is a plain RGB image: no alpha, nothing masked.
    Image plain(w, h, 3);
    write_png(scratch.file("opaque.png"), plain);

    const RgbaImage decoded = read_image_rgba(scratch.file("a.png"));
    ASSERT_TRUE(decoded.has_alpha);
    EXPECT_EQ(decoded.pixels, rgba);
    EXPECT_FALSE(read_image_rgba(scratch.file("opaque.png")).has_alpha);

    run_generate(document, {{"masking_mode", "alpha"}}, {}, {{"fix_coverage", false}});
    const Mask* mask = chunk.find_mask(0);
    ASSERT_NE(mask, nullptr);
    EXPECT_EQ(mask->width, w);
    EXPECT_EQ(mask->height, h);
    EXPECT_EQ(mask->source, "alpha");
    EXPECT_FALSE(mask->invert);
    EXPECT_GE(iou(*mask, truth), 0.999);
    EXPECT_EQ(mask->data, truth.data);

    const Mask* opaque = chunk.find_mask(1);
    ASSERT_NE(opaque, nullptr);
    EXPECT_DOUBLE_EQ(mask_set_fraction(*opaque), 1.0);
}

TEST(Masks, BackgroundOnTurntable) {
    // No turntable fixture exists in the tree, so this is a synthetic stand-in:
    // a noisy near-uniform backdrop with a coloured textured subject on it, seen
    // from three "turntable" positions of the subject.
    Scratch scratch;
    const int w = 120;
    const int h = 90;
    Document document;
    Chunk& chunk = make_chunk(document, scratch, w, h, 100.0, {"t0", "t1", "t2"});
    std::mt19937 engine(11U);
    std::vector<Mask> truths;
    for (int k = 0; k < 3; ++k) {
        const double cx = 40.0 + 20.0 * k;
        const double cy = 45.0;
        Image image(w, h, 3);
        Mask truth;
        truth.width = w;
        truth.height = h;
        truth.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), 0);
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const double dx = x - cx;
                const double dy = y - cy;
                const bool inside = dx * dx / 900.0 + dy * dy / 625.0 < 1.0;
                for (int c = 0; c < 3; ++c) {
                    const double noise = rng::unit_interval(engine);
                    const double value = inside ? 20.0 + 100.0 * noise : 205.0 + 4.0 * noise;
                    image.at(x, y, c) = static_cast<std::uint8_t>(value);
                }
                truth.data[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                           static_cast<std::size_t>(x)] = inside ? 255 : 0;
            }
        }
        write_png(scratch.file("t" + std::to_string(k) + ".png"), image);
        truths.push_back(std::move(truth));
    }
    run_generate(document, {{"masking_mode", "background"}});  // defaults: tolerance 10, auto
    for (int k = 0; k < 3; ++k) {
        const Mask* mask = chunk.find_mask(k);
        ASSERT_NE(mask, nullptr);
        EXPECT_EQ(mask->source, "background");
        EXPECT_GE(iou(*mask, truths[static_cast<std::size_t>(k)]), 0.95) << "camera " << k;
    }

    // An explicit colour and the parser.
    std::uint8_t rgb[3] = {0, 0, 0};
    EXPECT_TRUE(mask::parse_background_colour("#cdcdcd", rgb));
    EXPECT_EQ(rgb[0], 0xCD);
    EXPECT_TRUE(mask::parse_background_colour("1, 2,3", rgb));
    EXPECT_EQ(rgb[2], 3);
    EXPECT_FALSE(mask::parse_background_colour("1,2", rgb));
    EXPECT_FALSE(mask::parse_background_colour("1,2,300", rgb));
    EXPECT_FALSE(mask::parse_background_colour("#12345", rgb));
    run_generate(document, {{"masking_mode", "background"}, {"background_colour", "207,207,207"}},
                 {{"tolerance", 12}}, {{"fix_coverage", false}});
    EXPECT_GE(iou(*chunk.find_mask(0), truths[0]), 0.95);
    EXPECT_THROW(run_generate(document, {{"masking_mode", "background"},
                                         {"background_colour", "not a colour"}}),
                 ValueError);
}

TEST(Masks, ModelSilhouette) {
    const Eigen::Vector3d centre(0.0, 0.0, 5.0);
    const Mesh mesh = make_sphere(centre, 1.0, 4);
    const int w = 320;
    const int h = 240;
    const Calibration cal = Calibration::initial(CameraType::Frame, w, h, 400.0);
    const Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    const Eigen::Vector3d t = Eigen::Vector3d::Zero();

    const GeoRaster<std::uint8_t> silhouette = render_mask(mesh, cal, R, t, w, h);
    std::size_t area = 0;
    for (const std::uint8_t v : silhouette.data) area += v == 255 ? 1U : 0U;
    const double pr = 400.0 / std::sqrt(24.0);
    const double analytic = 3.14159265358979323846 * pr * pr;
    EXPECT_NEAR(static_cast<double>(area), analytic, 0.01 * analytic);

    const Mask generated = mask::mask_from_model(mesh, cal, R, t, w, h, 0.0);
    int rim_pixels = 0;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const bool inside = silhouette.at(x, y) == 255;
            if (inside) {
                ASSERT_EQ(at(generated, x, y), 255) << x << "," << y;  // never masked
            }
            const double r = std::hypot(x + 0.5 - 160.0, y + 0.5 - 120.0);
            if (r > pr + 4.0) {
                ASSERT_EQ(at(generated, x, y), 0) << x << "," << y;  // far outside: masked
            }
            if (!inside && at(generated, x, y) == 255) ++rim_pixels;
        }
    }
    EXPECT_GT(rim_pixels, 0);  // the 2 px rim

    // Depth band: only the cap nearer than 4.3 survives (camera Z of the surface).
    const Mask cap = mask::mask_from_model(mesh, cal, R, t, w, h, 4.3);
    EXPECT_EQ(at(cap, 160, 120), 255);
    EXPECT_EQ(at(cap, 160 + 70, 120), 0);
    EXPECT_LT(mask_set_fraction(cap), mask_set_fraction(generated));

    // Through the task, with a model asset, an unaligned camera skipped.
    Scratch scratch;
    Document document;
    Chunk& chunk = make_chunk(document, scratch, w, h, 400.0, {"m0", "m1"});
    chunk.cameras()[1].enabled = false;
    ModelAsset& asset = chunk.add_model("sphere");
    *asset.data = mesh;
    run_generate(document, {{"masking_mode", "model"}}, {{"model_asset_id", asset.id}},
                 {{"fix_coverage", false}});
    const Mask* made = chunk.find_mask(0);
    ASSERT_NE(made, nullptr);
    EXPECT_EQ(made->source, "model");
    EXPECT_EQ(made->data, generated.data);
    EXPECT_EQ(chunk.find_mask(1), nullptr);
    EXPECT_THROW(run_generate(document, {{"masking_mode", "model"}}, {{"model_asset_id", 999}}),
                 ValueError);
    EXPECT_THROW(run_generate(document, {{"masking_mode", "model"}}, {}, {}, {}, {"m1"}), Error);
}

TEST(Masks, FileTemplateSubstitution) {
    EXPECT_EQ(mask::resolve_mask_template("{filename}_mask.png", "IMG_01", "cam", 3),
              "IMG_01_mask.png");
    EXPECT_EQ(mask::resolve_mask_template("{camera_label}-{index}.png", "IMG_01", "left", 3),
              "left-3.png");
    EXPECT_EQ(mask::resolve_mask_template("plain.png", "a", "b", 0), "plain.png");
    EXPECT_THROW(mask::resolve_mask_template("{nope}.png", "a", "b", 0), ValueError);
    EXPECT_THROW(mask::resolve_mask_template("{filename.png", "a", "b", 0), ValueError);
    EXPECT_THROW(mask::resolve_mask_template("a}.png", "a", "b", 0), ValueError);

    // Per camera, resampled (8x6 file onto a 16x12 sensor), thresholded at 128.
    Scratch scratch;
    Document document;
    Chunk& chunk = make_chunk(document, scratch, 16, 12, 20.0, {"alpha_cam", "beta_cam"});
    const auto write_half = [&](const std::string& name, bool left_white) {
        Image small(8, 6, 1);
        for (int y = 0; y < 6; ++y) {
            for (int x = 0; x < 8; ++x) {
                small.at(x, y, 0) = ((x < 4) == left_white) ? 255 : 0;
            }
        }
        write_png(scratch.file(name), small);
    };
    write_half("alpha_cam_mask.png", true);
    write_half("beta_cam_mask.png", false);
    run_generate(document, {{"masking_mode", "file"}}, {}, {{"fix_coverage", false}});
    const Mask* a = chunk.find_mask(0);
    const Mask* b = chunk.find_mask(1);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(a->width, 16);
    EXPECT_EQ(a->height, 12);
    EXPECT_EQ(a->source, "file");
    for (int y = 0; y < 12; ++y) {
        EXPECT_EQ(at(*a, 1, y), 255);
        EXPECT_EQ(at(*a, 14, y), 0);
        EXPECT_EQ(at(*b, 1, y), 0);
        EXPECT_EQ(at(*b, 14, y), 255);
    }
    // The two files are opposites, so the camera each name resolved to matters.
    EXPECT_EQ(mask_set_fraction(*a) + mask_set_fraction(*b), 1.0);

    // {camera_label}/{index} with an explicit directory.
    const fs::path other = scratch.dir() / "masks";
    fs::create_directories(other);
    Image full(16, 12, 1);
    for (int y = 0; y < 12; ++y) {
        for (int x = 0; x < 16; ++x) full.at(x, y, 0) = 255;
    }
    write_png((other / "alpha_cam_0.png").string(), full);
    run_generate(document,
                 {{"masking_mode", "file"},
                  {"filename_template", "{camera_label}_{index}.png"},
                  {"path", other.string()}},
                 {}, {{"fix_coverage", false}}, {}, {"alpha_cam"});
    EXPECT_DOUBLE_EQ(mask_set_fraction(*chunk.find_mask(0)), 1.0);

    // A missing mask file is an error naming the camera, and nothing changes.
    const std::uint64_t revision = chunk.find_mask(1)->revision;
    EXPECT_THROW(run_generate(document,
                              {{"masking_mode", "file"}, {"filename_template", "missing_{index}.png"}}),
                 Error);
    EXPECT_EQ(chunk.find_mask(1)->revision, revision);
}

TEST(Masks, OperationSemantics) {
    Scratch scratch;
    Document document;
    Chunk& chunk = make_chunk(document, scratch, 16, 16, 20.0, {"cam"});
    // New mask (from file): the top half is set. Existing mask: the left half.
    Image top(16, 16, 1);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) top.at(x, y, 0) = y < 8 ? 255 : 0;
    }
    write_png(scratch.file("cam_mask.png"), top);

    const auto seed_existing = [&] {
        Mask left;
        left.camera_id = 0;
        left.width = 16;
        left.height = 16;
        left.data.assign(256, 0);
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 8; ++x) left.data[static_cast<std::size_t>(y) * 16 + static_cast<std::size_t>(x)] = 255;
        }
        chunk.set_mask(left);
    };
    const auto expect_quadrants = [&](bool tl, bool tr, bool bl, bool br, const char* what) {
        const Mask* m = chunk.find_mask(0);
        ASSERT_NE(m, nullptr) << what;
        for (int y = 0; y < 16; ++y) {
            for (int x = 0; x < 16; ++x) {
                const bool want = y < 8 ? (x < 8 ? tl : tr) : (x < 8 ? bl : br);
                ASSERT_EQ(at(*m, x, y), want ? 255 : 0) << what << " at " << x << "," << y;
            }
        }
    };
    const std::map<std::string, bool> no_fix = {{"fix_coverage", false}};
    seed_existing();
    run_generate(document, {{"masking_mode", "file"}, {"operation", "replace"}}, {}, no_fix);
    expect_quadrants(true, true, false, false, "replace");
    seed_existing();
    run_generate(document, {{"masking_mode", "file"}, {"operation", "union"}}, {}, no_fix);
    expect_quadrants(true, true, true, false, "union");
    seed_existing();
    run_generate(document, {{"masking_mode", "file"}, {"operation", "intersection"}}, {}, no_fix);
    expect_quadrants(true, false, false, false, "intersection");
    seed_existing();
    run_generate(document, {{"masking_mode", "file"}, {"operation", "difference"}}, {}, no_fix);
    expect_quadrants(false, false, true, false, "difference");  // existing minus new

    // Without an existing mask every operation just stores the result.
    chunk.remove_mask(0);
    run_generate(document, {{"masking_mode", "file"}, {"operation", "difference"}}, {}, no_fix);
    expect_quadrants(true, true, false, false, "difference without existing");

    EXPECT_THROW(run_generate(document, {{"masking_mode", "file"}, {"operation", "xor"}}), ValueError);
    EXPECT_THROW(run_generate(document, {{"masking_mode", "teleport"}}), ValueError);
    EXPECT_THROW(run_generate(document, {{"masking_mode", "ai"}}), Error);

    // fix_coverage closes a small hole in the result.
    Image holed(16, 16, 1);
    for (int y = 0; y < 16; ++y) {
        for (int x = 0; x < 16; ++x) holed.at(x, y, 0) = (x == 7 && y == 7) ? 0 : 255;
    }
    write_png(scratch.file("cam_mask.png"), holed);
    run_generate(document, {{"masking_mode", "file"}}, {}, no_fix);
    EXPECT_EQ(at(*chunk.find_mask(0), 7, 7), 0);
    run_generate(document, {{"masking_mode", "file"}}, {}, {{"fix_coverage", true}});
    EXPECT_EQ(at(*chunk.find_mask(0), 7, 7), 255);
}

// -- defocus and ai modes (WP-15.9) -------------------------------------------

TEST(Masks, DefocusOnBlurredSet) {
    // Twelve synthetic photographs; four have a known out-of-focus rectangle. The
    // band within 14 px of a rectangle's edge is not scored: where the boundary
    // falls inside it depends on the filter widths, not on the detector's
    // quality.
    constexpr int kW = 768;
    constexpr int kH = 576;
    constexpr int kBand = 14;
    const std::map<int, scene::SceneRect> blurred_at = {
        {1, {0, 0, 300, kH}},
        {4, {400, 280, kW, kH}},
        {7, {200, 140, 560, 440}},
        {10, {0, 0, kW, 200}},
    };
    Scratch scratch;
    Document document;
    std::vector<std::string> labels;
    for (int i = 0; i < 12; ++i) labels.push_back("s" + std::to_string(i));
    Chunk& chunk = make_chunk(document, scratch, kW, kH, 800.0, labels);
    for (int i = 0; i < 12; ++i) {
        const auto found = blurred_at.find(i);
        std::vector<scene::SceneRect> regions;
        if (found != blurred_at.end()) regions.push_back(found->second);
        const FloatImage photo =
            scene::make_defocus_scene(kW, kH, 100U + static_cast<unsigned>(i), 0.0, regions, 8.0);
        Image rgb(kW, kH, 3);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const auto level = static_cast<std::uint8_t>(
                    std::lround(255.0 * static_cast<double>(photo.at(x, y))));
                for (int c = 0; c < 3; ++c) rgb.at(x, y, c) = level;
            }
        }
        write_png(scratch.file(labels[static_cast<std::size_t>(i)] + ".png"), rgb);
    }

    run_generate(document, {{"masking_mode", "defocus"}}, {}, {{"fix_coverage", false}});

    std::size_t true_positive = 0;
    std::size_t false_positive = 0;
    std::size_t false_negative = 0;
    for (int i = 0; i < 12; ++i) {
        const Mask* mask = chunk.find_mask(i);
        ASSERT_NE(mask, nullptr) << i;
        ASSERT_EQ(mask->width, kW);
        EXPECT_EQ(mask->source, "defocus");
        EXPECT_EQ(mask->kind, MaskKind::Generated);
        const auto found = blurred_at.find(i);
        for (int y = 0; y < kH; ++y) {
            for (int x = 0; x < kW; ++x) {
                const bool detected = !mask_byte_set(at(*mask, x, y));
                if (found == blurred_at.end()) {
                    false_positive += detected ? 1U : 0U;
                    continue;
                }
                const scene::SceneRect& rect = found->second;
                if (rect.grown(-kBand).contains(x, y)) {
                    true_positive += detected ? 1U : 0U;
                    false_negative += detected ? 0U : 1U;
                } else if (!rect.grown(kBand).contains(x, y)) {
                    false_positive += detected ? 1U : 0U;
                }
            }
        }
    }
    ASSERT_GT(true_positive + false_negative, 0U);
    const double precision =
        static_cast<double>(true_positive) / static_cast<double>(true_positive + false_positive);
    const double recall =
        static_cast<double>(true_positive) / static_cast<double>(true_positive + false_negative);
    EXPECT_GE(precision, 0.9);
    EXPECT_GE(recall, 0.85);
}

TEST(Masks, DefocusThresholdParameter) {
    // blur_threshold 0 masks nothing: no response is below zero.
    Scratch scratch;
    Document document;
    Chunk& chunk = make_chunk(document, scratch, 256, 192, 300.0, {"a"});
    const std::vector<scene::SceneRect> regions = {scene::SceneRect{0, 0, 120, 192}};
    const FloatImage photo = scene::make_defocus_scene(256, 192, 3U, 0.0, regions, 6.0);
    Image rgb(256, 192, 3);
    for (int y = 0; y < 192; ++y) {
        for (int x = 0; x < 256; ++x) {
            const auto level = static_cast<std::uint8_t>(
                std::lround(255.0 * static_cast<double>(photo.at(x, y))));
            for (int c = 0; c < 3; ++c) rgb.at(x, y, c) = level;
        }
    }
    write_png(scratch.file("a.png"), rgb);
    run_generate(document, {{"masking_mode", "defocus"}}, {}, {{"fix_coverage", false}},
                 {{"blur_threshold", 0.0}});
    const Mask* generated = chunk.find_mask(0);
    ASSERT_NE(generated, nullptr);
    EXPECT_DOUBLE_EQ(mask::coverage(*generated), 1.0);
}

TEST(Masks, AiModeNeedsRuntimeAndModel) {
    // The real model is a pinned download that CI does not have: the mode is
    // accepted, then fails before any work with a message that says what to do.
    Scratch scratch;
    Document document;
    make_chunk(document, scratch, 32, 32, 40.0, {"a"});
    try {
        run_generate(document, {{"masking_mode", "ai"}});
        GTEST_SKIP() << "ONNX Runtime and the u2net model are present; nothing to check";
    } catch (const Error& error) {
        const std::string message = error.what();
        EXPECT_NE(message.find("masking_mode 'ai' is unavailable"), std::string::npos) << message;
    }
    EXPECT_THROW(run_generate(document, {{"masking_mode", "ai"}, {"ai_model", "no_such_model"}}),
                 Error);
}


}  // namespace alphashape
