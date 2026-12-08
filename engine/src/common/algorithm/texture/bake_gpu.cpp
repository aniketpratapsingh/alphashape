#include "common/algorithm/texture/bake_gpu.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

#include <Eigen/Core>

#include "gpu/gpu.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::texturing {
namespace {

namespace g = ::alphashape::gpu;

constexpr std::uint32_t kLanesPerGroup = 64;  // matches bake_texel.comp / bake_fill.comp
constexpr std::size_t kViewFloats = 40;       // per-view stride in the float table
constexpr std::size_t kViewUints = 4;         // per-view stride in the uint table
// Page rows per colour dispatch: bounds one dispatch to a modest slice of the
// page so run_batched can split the work into short submissions.
constexpr std::uint32_t kRowsPerDispatch = 64;
// Device bytes the page buffers plus the photographs may take together.
constexpr std::uint64_t kMaxDeviceBytes = 1536ULL << 20;
// Per texel: face (4) + barycentrics (12) + two colour buffers (24) + two
// coloured flags (8).
constexpr std::uint64_t kBytesPerTexel = 48;

struct ColourParams {
    std::uint32_t size;
    std::uint32_t row_offset;
    std::uint32_t row_count;
    std::uint32_t average;
    std::uint32_t correct;
    std::uint32_t view_count;
    std::uint32_t face_count;
};

struct FillParams {
    std::uint32_t size;
    std::uint32_t victims_chart;
};

std::atomic<int> g_enabled{-1};  // -1: not decided yet (read the environment once)
std::atomic<bool> g_force_failure{false};
std::atomic<std::uint64_t> g_run_count{0};

bool env_enabled() {
    const char* value = std::getenv("ALPHASHAPE_BAKE_GPU");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

std::uint64_t image_bytes(const std::vector<TexView>& views) {
    std::uint64_t total = 0;
    for (const TexView& v : views) {
        if (v.image != nullptr) {
            total += static_cast<std::uint64_t>(v.image->width()) *
                     static_cast<std::uint64_t>(v.image->height()) * 4ULL;
        }
    }
    return total;
}

std::uint32_t ceil_div(std::uint32_t total, std::uint32_t lanes) {
    return (total + lanes - 1U) / lanes;
}

/// Per-view tables. Coordinates are shifted by `origin` (a point near the mesh
/// centre): the surface point becomes X' = X - origin, and the camera
/// translation t' = R * origin + t keeps R X' + t' equal to R X + t.
void build_view_tables(const std::vector<TexView>& views,
                       const std::vector<std::array<double, 3>>& gains,
                       const Eigen::Vector3d& origin, std::vector<float>& view_f,
                       std::vector<std::uint32_t>& view_u, std::vector<std::uint32_t>& pixels) {
    view_f.assign(views.size() * kViewFloats, 0.0F);
    view_u.assign(views.size() * kViewUints, 0U);
    for (std::size_t v = 0; v < views.size(); ++v) {
        const TexView& view = views[v];
        float* f = &view_f[v * kViewFloats];
        const Eigen::Vector3d t = view.R * origin + view.t;
        const Eigen::Vector3d centre = -view.R.transpose() * t;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                f[r * 3 + c] = static_cast<float>(view.R(r, c));
            }
            f[9 + r] = static_cast<float>(t[r]);
            f[12 + r] = static_cast<float>(centre[r]);
        }
        const Calibration& cal = view.calibration;
        const double params[13] = {cal.f,  cal.cx, cal.cy, cal.b1, cal.b2, cal.k1, cal.k2,
                                   cal.k3, cal.k4, cal.p1, cal.p2, cal.p3, cal.p4};
        for (int k = 0; k < 13; ++k) {
            f[15 + k] = static_cast<float>(params[k]);
        }
        for (std::size_t c = 0; c < 3; ++c) {
            f[28 + c] = static_cast<float>(v < gains.size() ? gains[v][c] : 1.0);
        }

        std::uint32_t* u = &view_u[v * kViewUints];
        u[0] = static_cast<std::uint32_t>(pixels.size());
        u[1] = static_cast<std::uint32_t>(cal.width);
        u[2] = static_cast<std::uint32_t>(cal.height);
        u[3] = cal.type == CameraType::Frame ? 0U : (cal.type == CameraType::Fisheye ? 1U : 2U);

        const Image& image = *view.image;
        const int channels = image.channels();
        pixels.reserve(pixels.size() + static_cast<std::size_t>(image.width()) *
                                           static_cast<std::size_t>(image.height()));
        for (int y = 0; y < image.height(); ++y) {
            for (int x = 0; x < image.width(); ++x) {
                const std::uint32_t r = image.at(x, y, 0);
                const std::uint32_t gch = image.at(x, y, channels == 1 ? 0 : 1);
                const std::uint32_t b = image.at(x, y, channels == 1 ? 0 : 2);
                pixels.push_back(r | (gch << 8U) | (b << 16U));
            }
        }
    }
}

bool run_device(const Mesh& mesh, const std::vector<TexView>& views, const FaceViews& face_views,
                const std::vector<std::int32_t>& texel_face, const std::vector<float>& texel_bary,
                const std::vector<std::array<double, 3>>& gains, int page_size,
                const BakeOptions& options, Image& out) {
    const std::shared_ptr<g::Context> context = g::default_context();
    if (!context) {
        throw g::Error("no GPU context");
    }
    if (g_force_failure.exchange(false)) {
        throw g::Error("forced failure (test hook)");
    }
    const std::size_t n = static_cast<std::size_t>(page_size) * static_cast<std::size_t>(page_size);
    if (texel_face.size() != n || texel_bary.size() != n * 3) {
        throw g::Error("texel map size does not match the page");
    }

    // Geometry, relative to the mesh centre so single precision stays accurate.
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    for (const Eigen::Vector3d& v : mesh.vertices) {
        origin += v;
    }
    if (!mesh.vertices.empty()) {
        origin /= static_cast<double>(mesh.vertices.size());
    }
    std::vector<float> verts(std::max<std::size_t>(mesh.vertices.size() * 3, 3), 0.0F);
    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        for (std::size_t k = 0; k < 3; ++k) {
            verts[i * 3 + k] = static_cast<float>(mesh.vertices[i][static_cast<int>(k)] -
                                                  origin[static_cast<int>(k)]);
        }
    }
    const std::size_t face_count = mesh.faces.size();
    std::vector<std::int32_t> faces(std::max<std::size_t>(face_count * 3, 3), 0);
    for (std::size_t f = 0; f < face_count; ++f) {
        for (int k = 0; k < 3; ++k) {
            faces[f * 3 + static_cast<std::size_t>(k)] = mesh.faces[f][k];
        }
    }
    std::vector<std::int32_t> best(std::max<std::size_t>(face_count, 1), -1);
    std::copy(face_views.best.begin(), face_views.best.end(), best.begin());

    const bool average = options.blending == BlendingMode::Average;
    std::vector<std::uint32_t> vis_offset(face_count + 1, 0U);
    std::vector<std::int32_t> vis_list;
    if (average) {
        for (std::size_t f = 0; f < face_count; ++f) {
            const std::vector<int>& visible = face_views.visible[f];
            vis_list.insert(vis_list.end(), visible.begin(), visible.end());
            vis_offset[f + 1] = static_cast<std::uint32_t>(vis_list.size());
        }
    }
    if (vis_list.empty()) {
        vis_list.push_back(-1);
    }

    std::vector<float> view_f;
    std::vector<std::uint32_t> view_u;
    std::vector<std::uint32_t> pixels;
    build_view_tables(views, gains, origin, view_f, view_u, pixels);
    if (pixels.empty()) {
        pixels.push_back(0U);
    }

    using Kind = g::MemoryKind;
    g::Buffer b_verts = g::Buffer::of(*context, verts, Kind::DeviceLocal);
    g::Buffer b_faces = g::Buffer::of(*context, faces, Kind::DeviceLocal);
    g::Buffer b_texel_face = g::Buffer::of(*context, texel_face, Kind::DeviceLocal);
    g::Buffer b_texel_bary = g::Buffer::of(*context, texel_bary, Kind::DeviceLocal);
    g::Buffer b_best = g::Buffer::of(*context, best, Kind::DeviceLocal);
    g::Buffer b_vis_offset = g::Buffer::of(*context, vis_offset, Kind::DeviceLocal);
    g::Buffer b_vis_list = g::Buffer::of(*context, vis_list, Kind::DeviceLocal);
    g::Buffer b_view_f = g::Buffer::of(*context, view_f, Kind::DeviceLocal);
    g::Buffer b_view_u = g::Buffer::of(*context, view_u, Kind::DeviceLocal);
    g::Buffer b_pixels = g::Buffer::of(*context, pixels, Kind::DeviceLocal);
    // Two colour/flag buffers, ping-ponged by the fill sweeps. The colour pass
    // only writes coloured texels, so both start zeroed.
    g::Buffer colors[2];
    g::Buffer colored[2];
    {
        const std::vector<float> zero_colors(n * 3, 0.0F);
        const std::vector<std::uint32_t> zero_flags(n, 0U);
        for (int k = 0; k < 2; ++k) {
            colors[k] = g::Buffer::of(*context, zero_colors, Kind::DeviceLocal);
            colored[k] = g::Buffer::of(*context, zero_flags, Kind::DeviceLocal);
        }
    }

    const auto size = static_cast<std::uint32_t>(page_size);
    const bool correct = options.color_correction && options.blending != BlendingMode::Disabled;
    std::vector<g::Dispatch> dispatches;
    for (std::uint32_t row = 0; row < size; row += kRowsPerDispatch) {
        const std::uint32_t rows = std::min(kRowsPerDispatch, size - row);
        g::Dispatch d;
        d.kernel = "bake_texel";
        d.buffers = {&b_verts,   &b_faces,    &b_texel_face, &b_texel_bary, &b_best,
                     &b_vis_offset, &b_vis_list, &b_view_f,    &b_view_u,     &b_pixels,
                     &colors[0], &colored[0]};
        d.push_constants =
            g::push(ColourParams{size, row, rows, average ? 1U : 0U, correct ? 1U : 0U,
                                 static_cast<std::uint32_t>(views.size()),
                                 static_cast<std::uint32_t>(face_count)});
        d.groups = {ceil_div(size, kLanesPerGroup), rows, 1};
        dispatches.push_back(std::move(d));
    }
    g::BatchLimiter limiter(/*dispatches_per_step=*/1, /*initial_steps=*/1, /*max_steps=*/4096);
    g::run_batched(*context, dispatches, limiter);

    // Fill sweeps: each is one dispatch, followed by a read of the change count.
    g::Buffer changed = g::make_buffer(*context, sizeof(std::uint32_t), Kind::HostVisible);
    int current = 0;
    const auto sweep = [&](bool victims_chart) -> std::uint32_t {
        const std::uint32_t zero = 0U;
        changed.upload(&zero, sizeof(zero));
        g::Dispatch d;
        d.kernel = "bake_fill";
        d.buffers = {&b_texel_face, &colors[current],       &colored[current],
                     &colors[1 - current], &colored[1 - current], &changed};
        d.push_constants = g::push(FillParams{size, victims_chart ? 1U : 0U});
        d.groups = {ceil_div(size, kLanesPerGroup), size, 1};
        g::run(*context, {d});
        current = 1 - current;
        return changed.read<std::uint32_t>(1)[0];
    };
    if (options.fill_holes) {
        int sweeps = 0;
        while (sweep(true) != 0U) {
            if (++sweeps >= kBakeGpuMaxFillSweeps) {
                throw g::Error("hole fill did not converge within the sweep cap");
            }
        }
    }
    for (int pass = 0; pass < options.dilation_px; ++pass) {
        sweep(false);
    }

    const std::vector<float> result = colors[current].read<float>(n * 3);
    out = Image(page_size, page_size, 3);
    for (std::size_t ti = 0; ti < n; ++ti) {
        const auto x = static_cast<int>(ti % static_cast<std::size_t>(page_size));
        const auto y = static_cast<int>(ti / static_cast<std::size_t>(page_size));
        for (int c = 0; c < 3; ++c) {
            const double v = std::clamp(static_cast<double>(result[ti * 3 + static_cast<std::size_t>(c)]),
                                        0.0, 255.0);
            out.at(x, y, c) = static_cast<std::uint8_t>(std::lround(v));
        }
    }
    g_run_count.fetch_add(1);
    return true;
}

}  // namespace

bool bake_gpu_set_enabled(bool enabled) {
    const int previous = g_enabled.exchange(enabled ? 1 : 0);
    return previous < 0 ? env_enabled() : previous != 0;
}

bool bake_gpu_enabled() {
    int value = g_enabled.load();
    if (value < 0) {
        const int decided = env_enabled() ? 1 : 0;
        g_enabled.compare_exchange_strong(value, decided);
        value = g_enabled.load();
    }
    return value != 0;
}

bool bake_gpu_supported(const std::vector<TexView>& views, int page_size) {
    if (!bake_gpu_enabled() || page_size < 16 || page_size > kBakeGpuMaxPage ||
        views.empty() || views.size() > kBakeGpuMaxViews) {
        return false;
    }
    for (const TexView& v : views) {
        if (v.image == nullptr || v.image->empty() ||
            (v.image->channels() != 1 && v.image->channels() != 3)) {
            return false;
        }
    }
    const std::uint64_t texels =
        static_cast<std::uint64_t>(page_size) * static_cast<std::uint64_t>(page_size);
    if (image_bytes(views) > kBakeGpuMaxImageBytes ||
        texels * kBytesPerTexel + image_bytes(views) > kMaxDeviceBytes) {
        return false;
    }
    return g::available() && g::enabled();
}

bool bake_texture_device(const Mesh& mesh, const std::vector<TexView>& views,
                         const FaceViews& face_views, const std::vector<std::int32_t>& texel_face,
                         const std::vector<float>& texel_bary,
                         const std::vector<std::array<double, 3>>& gains, int page_size,
                         const BakeOptions& options, Image& out) {
    if (!bake_gpu_supported(views, page_size)) {
        return false;
    }
    return g::with_fallback<bool>(
        "texture bake",
        [&] {
            return run_device(mesh, views, face_views, texel_face, texel_bary, gains, page_size,
                              options, out);
        },
        [] { return false; });
}

void bake_gpu_force_failure(bool value) { g_force_failure.store(value); }

std::uint64_t bake_gpu_run_count() { return g_run_count.load(); }

}  // namespace alphashape::texturing
