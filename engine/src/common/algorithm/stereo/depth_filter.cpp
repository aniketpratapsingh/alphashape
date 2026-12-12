#include "common/algorithm/stereo/depth_filter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "base/utils/error.hpp"
#include "model/camera/calibration.hpp"

namespace alphashape::stereo {

namespace {

/// The calibration parameters packed in the order try_project_point() expects.
/// The support test projects every candidate per pixel per neighbour, so it
/// packs once per view and calls the throw-free forward model directly rather
/// than going through Calibration::project() (which throws, and so cannot be
/// inlined into the loop).
struct Projector {
    CameraType type = CameraType::Frame;
    int width = 0;
    int height = 0;
    double params[kCalibrationParamCount] = {};

    explicit Projector(const Calibration& c)
        : type(c.type), width(c.width), height(c.height) {
        params[0] = c.f;
        params[1] = c.cx;
        params[2] = c.cy;
        params[3] = c.b1;
        params[4] = c.b2;
        params[5] = c.k1;
        params[6] = c.k2;
        params[7] = c.k3;
        params[8] = c.k4;
        params[9] = c.p1;
        params[10] = c.p2;
        params[11] = c.p3;
        params[12] = c.p4;
    }

    /// Project a camera-frame point to pixels; false where the model is
    /// undefined (Frame behind the image plane, Fisheye at the origin).
    bool operator()(const Eigen::Vector3d& p_cam, Eigen::Vector2d& pixel_out) const {
        const double p[3] = {p_cam.x(), p_cam.y(), p_cam.z()};
        double out[2] = {0.0, 0.0};
        if (!try_project_point<double>(type, width, height, params, p, out)) {
            return false;
        }
        pixel_out = Eigen::Vector2d(out[0], out[1]);
        return true;
    }
};


// The mode table: OUR calibration of what each FilterMode means (votes in the
// spirit of Schoenberger et al. 2016 geometric consistency and PMVS-style
// support; the numbers are ours). It is data, not scattered constants, so a
// reviewer sees the four modes side by side and a measurement can re-tune a
// row without touching the algorithm.
//
// Columns: neighbours that must agree | occlusion test | speckle divisor (a
// component under pixels / divisor is dropped, floored at kMinSpecklePixels) |
// bilateral radius in pixels.
//
// Moderate is the BuildDepthMaps default and its row is exactly the behaviour
// that shipped before the table existed (2 votes, 1/2000 speckle, no occlusion
// test, no smoothing), so default results do not move. Only Aggressive gains
// the strict occlusion test and the bilateral step. Mild and Moderate can opt
// into the same stages per call through FilterOptions.
constexpr FilterModeParams kModeTable[] = {
    /* Disabled   */ {0, OcclusionTest::Off, 0, 0},
    /* Mild       */ {1, OcclusionTest::Off, 4000, 0},
    /* Moderate   */ {2, OcclusionTest::Off, 2000, 0},
    /* Aggressive */ {3, OcclusionTest::Strict, 1000, 3},
};

constexpr std::size_t kMinSpecklePixels = 4;

// Bilateral smoothing: spatial sigma is radius / 2 pixels; the range sigma is a
// relative depth difference, and a neighbour farther than kSpeckleRelativeDepth
// from the centre is a depth edge and never contributes. Ours.
constexpr double kBilateralRangeSigma = 0.01;

// Two 4-connected pixels join the same component when their depths agree to
// within this relative difference. Ours, to be tuned.
constexpr double kSpeckleRelativeDepth = 0.03;

// Anything at or below this is treated as "behind the camera / no ray".
constexpr double kDepthEps = 1e-9;

std::string lower_ascii(const std::string& text) {
    std::string out = text;
    for (char& c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

// Throws when a DepthView is unusable: no map, a map whose array sizes do not
// match its pixel count, or a calibration that disagrees with the map geometry.
void validate_view(const DepthView& view, const char* role) {
    if (view.map == nullptr && view.store != nullptr) {
        const DepthMapInfo* info = view.store->info(view.store_camera);
        if (info == nullptr) {
            throw ValueError(std::string("filter_depth_map: ") + role +
                             " camera has no map in the depth-map store");
        }
        if (view.calibration.width != info->width || view.calibration.height != info->height) {
            throw ValueError(std::string("filter_depth_map: ") + role +
                             " calibration size does not match its depth map");
        }
        return;
    }
    const DepthMap* map = view.map;
    if (map == nullptr) {
        throw ValueError(std::string("filter_depth_map: ") + role + " depth map is null");
    }
    if (map->width < 0 || map->height < 0) {
        throw ValueError(std::string("filter_depth_map: ") + role + " map has negative size");
    }
    const std::size_t pixels = static_cast<std::size_t>(map->width) *
                               static_cast<std::size_t>(map->height);
    if (map->depths.size() != pixels) {
        throw ValueError(std::string("filter_depth_map: ") + role +
                         " depths array size does not match map size");
    }
    if (!map->normals.empty() && map->normals.size() != 3 * pixels) {
        throw ValueError(std::string("filter_depth_map: ") + role +
                         " normals array size does not match map size");
    }
    if (!map->confidence.empty() && map->confidence.size() != pixels) {
        throw ValueError(std::string("filter_depth_map: ") + role +
                         " confidence array size does not match map size");
    }
    if (!map->flags.empty() && map->flags.size() != pixels) {
        throw ValueError(std::string("filter_depth_map: ") + role +
                         " flags array size does not match map size");
    }
    if (view.calibration.width != map->width || view.calibration.height != map->height) {
        throw ValueError(std::string("filter_depth_map: ") + role +
                         " calibration size does not match its depth map");
    }
}

// Neighbours needed to keep a pixel; clamped to the number actually available
// (never below 1 when at least one neighbour exists and any support is asked
// for; 0 when none exist).
int required_support(int requested, int neighbour_count) {
    if (neighbour_count <= 0 || requested <= 0) {
        return 0;
    }
    return std::min(requested, neighbour_count);
}

/// Edge-preserving smoothing of the surviving depths, in place. Pixels without a
/// depth are neither read nor written, so validity, confidence, flags and
/// normals are untouched.
void bilateral_smooth(std::vector<float>& depths, int width, int height, int radius) {
    const std::vector<float> source = depths;
    const double sigma_s = std::max(1.0, 0.5 * radius);
    const int span = 2 * radius + 1;
    std::vector<double> spatial(static_cast<std::size_t>(span) * static_cast<std::size_t>(span));
    for (int dj = -radius; dj <= radius; ++dj) {
        for (int di = -radius; di <= radius; ++di) {
            spatial[static_cast<std::size_t>(dj + radius) * static_cast<std::size_t>(span) +
                    static_cast<std::size_t>(di + radius)] =
                std::exp(-static_cast<double>(di * di + dj * dj) / (2.0 * sigma_s * sigma_s));
        }
    }
    const double inv_range = 1.0 / (2.0 * kBilateralRangeSigma * kBilateralRangeSigma);
#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static)
#endif
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * static_cast<std::size_t>(width) +
                                    static_cast<std::size_t>(i);
            const double centre = static_cast<double>(source[idx]);
            if (!(centre > 0.0)) {
                continue;
            }
            double sum = 0.0;
            double weight_sum = 0.0;
            for (int dj = -radius; dj <= radius; ++dj) {
                const int nj = j + dj;
                if (nj < 0 || nj >= height) {
                    continue;
                }
                for (int di = -radius; di <= radius; ++di) {
                    const int ni = i + di;
                    if (ni < 0 || ni >= width) {
                        continue;
                    }
                    const double value = static_cast<double>(
                        source[static_cast<std::size_t>(nj) * static_cast<std::size_t>(width) +
                               static_cast<std::size_t>(ni)]);
                    if (!(value > 0.0)) {
                        continue;
                    }
                    const double rel = (value - centre) / centre;
                    if (std::abs(rel) >= kSpeckleRelativeDepth) {
                        continue;  // a depth edge: do not blur across it
                    }
                    const double w =
                        spatial[static_cast<std::size_t>(dj + radius) * static_cast<std::size_t>(span) +
                                static_cast<std::size_t>(di + radius)] *
                        std::exp(-rel * rel * inv_range);
                    sum += w * value;
                    weight_sum += w;
                }
            }
            if (weight_sum > 0.0) {
                depths[idx] = static_cast<float>(sum / weight_sum);
            }
        }
    }
}

}  // namespace

FilterModeParams filter_mode_params(FilterMode mode) {
    const std::size_t index = static_cast<std::size_t>(mode);
    return kModeTable[index < 4 ? index : 0];
}

FilterMode parse_filter_mode(const std::string& text) {
    const std::string key = lower_ascii(text);
    if (key == "disabled") return FilterMode::Disabled;
    if (key == "mild") return FilterMode::Mild;
    if (key == "moderate") return FilterMode::Moderate;
    if (key == "aggressive") return FilterMode::Aggressive;
    throw ValueError("stereo::parse_filter_mode: unknown filter mode '" + text +
                     "' (valid: disabled, mild, moderate, aggressive)");
}

std::string to_string(FilterMode mode) {
    switch (mode) {
        case FilterMode::Disabled: return "disabled";
        case FilterMode::Mild: return "mild";
        case FilterMode::Moderate: return "moderate";
        case FilterMode::Aggressive: return "aggressive";
    }
    return "disabled";
}

DepthMap filter_depth_map(const DepthView& reference, const std::vector<DepthView>& neighbours,
                          const FilterOptions& options, FilterStats* stats) {
    return filter_depth_map(reference, neighbours, options, FilterOverrides{}, stats);
}

DepthMap filter_depth_map(const DepthView& reference, const std::vector<DepthView>& neighbours,
                          const FilterOptions& options, const FilterOverrides& overrides,
                          FilterStats* stats) {
    validate_view(reference, "reference");
    for (const DepthView& view : neighbours) {
        validate_view(view, "neighbour");
    }

    const DepthMap& src = *reference.map;
    const int width = src.width;
    const int height = src.height;
    const std::size_t pixels = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t ref_stride = static_cast<std::size_t>(width);

    DepthMap out;
    out.camera_id = src.camera_id;
    out.width = width;
    out.height = height;
    out.downscale = src.downscale;
    // Filtering changes the values, never the geometry they were estimated
    // against, so the fingerprint carries through unchanged and a filtered map
    // stays reusable by a later run. The output records WHICH mode produced it,
    // so a later run reuses it only when it asked for the same strength.
    out.alignment_fingerprint = src.alignment_fingerprint;
    out.filter_mode = static_cast<int>(options.mode);

    // Output arrays are always full-size: the caller asked for a filtered copy.
    // (`flags` is the exception: empty stays empty, so an unrepaired map is not
    // silently given a provenance array it never had.)
    out.depths.assign(pixels, -1.0f);
    out.normals.assign(src.normals.empty() ? 0 : 3 * pixels, 0.0f);
    out.confidence.assign(pixels, 0.0f);  // Confidence exists even for Disabled.
    // Provenance follows the pixel it describes: a repaired source pixel that
    // survives stays flagged (and a rejected one is cleared below with the rest
    // of its record), so re-filtering can never launder a synthetic depth into
    // a measured one. An empty source vector stays empty.
    out.flags = src.flags;

    const bool have_normals = !src.normals.empty();
    // The table row, with any explicit override applied on top.
    FilterModeParams params = filter_mode_params(options.mode);
    if (overrides.min_support) params.min_support = *overrides.min_support;
    if (overrides.occlusion) params.occlusion = *overrides.occlusion;
    if (overrides.speckle_divisor) params.speckle_divisor = *overrides.speckle_divisor;
    if (overrides.bilateral_radius) params.bilateral_radius = std::max(0, *overrides.bilateral_radius);
    const int neighbour_count = static_cast<int>(neighbours.size());
    const bool occlusion_on = params.occlusion != OcclusionTest::Off;
    const int need = required_support(params.min_support, neighbour_count);
    const double rel_tol = options.relative_depth_tolerance;
    const double reproj_tol = options.reprojection_tolerance_px;

    // Reference pose (X_cam = R * X_world + t) and its transpose for world reconstruction.
    const Eigen::Matrix3d R_ref_T = reference.R.transpose();
    const Eigen::Matrix3d& R_ref = reference.R;
    const Eigen::Vector3d& t_ref = reference.t;

    // Packed calibrations for the two projections in the inner loop, so the
    // throw-free forward model is called directly (no exception, no try/catch).
    const Projector project_reference(reference.calibration);
    std::vector<Projector> project_neighbour;
    // Each neighbour's grid and depth lookup: its resident map, or its store.
    struct NeighbourGrid {
        int width = 0;
        int height = 0;
        const DepthMap* map = nullptr;
        const DepthMapStore* store = nullptr;
        std::int32_t camera = -1;
        float depth_at(int x, int y) const {
            if (map != nullptr) {
                return map->depths[static_cast<std::size_t>(y) *
                                       static_cast<std::size_t>(width) +
                                   static_cast<std::size_t>(x)];
            }
            return store->depth_at(camera, x, y);
        }
    };
    std::vector<NeighbourGrid> grids;
    grids.reserve(neighbours.size());
    for (const DepthView& nb : neighbours) {
        NeighbourGrid grid;
        if (nb.map != nullptr) {
            grid.map = nb.map;
            grid.width = nb.map->width;
            grid.height = nb.map->height;
        } else {
            const DepthMapInfo* info = nb.store->info(nb.store_camera);
            grid.store = nb.store;
            grid.camera = nb.store_camera;
            grid.width = info->width;
            grid.height = info->height;
        }
        grids.push_back(grid);
    }
    project_neighbour.reserve(neighbours.size());
    for (const DepthView& nb : neighbours) {
        project_neighbour.emplace_back(nb.calibration);
    }

    // Per-pixel raw support count, parallel-friendly and output-only.
    std::vector<float> support_count(pixels, 0.0f);
    std::vector<std::uint8_t> pass_support(pixels, 0);

    std::size_t input_valid = 0;
    std::size_t supported_total = 0;

#if defined(ALPHASHAPE_HAVE_OPENMP)
#pragma omp parallel for schedule(static) reduction(+ : input_valid, supported_total)
#endif
    for (int j = 0; j < height; ++j) {
        for (int i = 0; i < width; ++i) {
            const std::size_t idx = static_cast<std::size_t>(j) * ref_stride +
                                    static_cast<std::size_t>(i);
            const float depth_f = src.depths[idx];
            if (!(depth_f > 0.0f)) {
                continue;  // includes the -1 sentinel and any non-positive value
            }
            ++input_valid;

            // Ray for this depth-map pixel, in the map's own convention.
            const double u = static_cast<double>(i) + 0.5;
            const double v = static_cast<double>(j) + 0.5;
            const Eigen::Vector3d bearing = reference.calibration.unproject({u, v});
            const double depth = static_cast<double>(depth_f);

            // World point this pixel asserts.
            const Eigen::Vector3d x_cam = bearing * depth;
            const Eigen::Vector3d x_world = R_ref_T * (x_cam - t_ref);

            int votes = 0;
            int occluded = 0;
            for (std::size_t nb_index = 0; nb_index < neighbours.size(); ++nb_index) {
                const DepthView& nb = neighbours[nb_index];
                const NeighbourGrid& nmap = grids[nb_index];

                // World -> neighbour camera.
                const Eigen::Vector3d x_n = nb.R * x_world + nb.t;
                // Project through the throw-free model: false wherever it is
                // undefined (a Frame camera behind the image plane).
                Eigen::Vector2d uv_n;
                if (!project_neighbour[nb_index](x_n, uv_n)) {
                    continue;
                }
                const double col = std::floor(uv_n.x());
                const double row = std::floor(uv_n.y());
                if (col < 0.0 || row < 0.0 ||
                    col >= static_cast<double>(nmap.width) ||
                    row >= static_cast<double>(nmap.height)) {
                    continue;  // projects outside the neighbour map
                }
                const int ni = static_cast<int>(col);
                const int nj = static_cast<int>(row);
                const float n_depth_f = nmap.depth_at(ni, nj);
                if (!(n_depth_f > 0.0f)) {
                    continue;  // neighbour has no depth here: no vote
                }

                const double predicted = x_n.norm();
                if (predicted <= kDepthEps) {
                    continue;
                }
                const double n_depth = static_cast<double>(n_depth_f);
                if (std::abs(n_depth - predicted) / predicted >= rel_tol) {
                    // Depths disagree. A neighbour that sees a clearly NEARER
                    // surface has the pixel hidden behind something.
                    if (occlusion_on && n_depth < predicted) {
                        ++occluded;
                    }
                    continue;
                }

                // Back-project the neighbour's own depth and project into the
                // reference to measure a reprojection error in pixels.
                const double nu = static_cast<double>(ni) + 0.5;
                const double nv = static_cast<double>(nj) + 0.5;
                const Eigen::Vector3d nb_bearing = nb.calibration.unproject({nu, nv});
                const Eigen::Vector3d nb_cam = nb_bearing * n_depth;
                const Eigen::Vector3d nb_world = nb.R.transpose() * (nb_cam - nb.t);
                const Eigen::Vector3d back_ref = R_ref * nb_world + t_ref;
                Eigen::Vector2d back_uv;
                if (!project_reference(back_ref, back_uv)) {
                    continue;  // undefined projection (Frame behind the plane)
                }
                const double du = back_uv.x() - u;
                const double dv = back_uv.y() - v;
                if (std::sqrt(du * du + dv * dv) >= reproj_tol) {
                    continue;  // reprojects too far from the reference pixel
                }

                ++votes;
            }

            support_count[idx] = static_cast<float>(votes);
            int pixel_need = need;
            if (params.occlusion == OcclusionTest::On && need > 0) {
                // Excused neighbours do not count toward what the pixel needs.
                pixel_need = std::max(1, std::min(need, neighbour_count - occluded));
            }
            const bool strict_reject = params.occlusion == OcclusionTest::Strict && occluded > 0;
            if (votes >= pixel_need && !strict_reject) {
                pass_support[idx] = 1;
                ++supported_total;
            }
        }
    }

    // Seed the output from pixels that survived the support test.
    for (std::size_t idx = 0; idx < pixels; ++idx) {
        if (pass_support[idx] == 0) {
            continue;
        }
        out.depths[idx] = src.depths[idx];
        out.confidence[idx] = support_count[idx];
        if (have_normals) {
            out.normals[3 * idx + 0] = src.normals[3 * idx + 0];
            out.normals[3 * idx + 1] = src.normals[3 * idx + 1];
            out.normals[3 * idx + 2] = src.normals[3 * idx + 2];
        }
    }

    std::size_t rejected_speckle = 0;

    // Speckle removal: drop small 4-connected components whose neighbours agree
    // in depth. Skipped entirely for Disabled.
    if (params.speckle_divisor > 0 && width > 0 && height > 0) {
        const std::size_t min_pixels =
            std::max(kMinSpecklePixels, pixels / params.speckle_divisor);
        std::vector<std::uint8_t> visited(pixels, 0);
        std::vector<std::size_t> stack;
        std::vector<std::size_t> component;

        for (std::size_t start = 0; start < pixels; ++start) {
            if (pass_support[start] == 0 || visited[start] != 0) {
                continue;
            }
            component.clear();
            stack.clear();
            stack.push_back(start);
            visited[start] = 1;
            while (!stack.empty()) {
                const std::size_t cur = stack.back();
                stack.pop_back();
                component.push_back(cur);

                const int ci = static_cast<int>(cur % ref_stride);
                const int cj = static_cast<int>(cur / ref_stride);
                const float cdepth = out.depths[cur];

                const int di[4] = {1, -1, 0, 0};
                const int dj[4] = {0, 0, 1, -1};
                for (int k = 0; k < 4; ++k) {
                    const int ni = ci + di[k];
                    const int nj = cj + dj[k];
                    if (ni < 0 || nj < 0 || ni >= width || nj >= height) {
                        continue;
                    }
                    const std::size_t nidx = static_cast<std::size_t>(nj) * ref_stride +
                                             static_cast<std::size_t>(ni);
                    if (pass_support[nidx] == 0 || visited[nidx] != 0) {
                        continue;
                    }
                    const float ndepth = out.depths[nidx];
                    const double denom = std::max(std::abs(static_cast<double>(cdepth)),
                                                  std::abs(static_cast<double>(ndepth)));
                    if (denom <= 0.0) {
                        continue;
                    }
                    if (std::abs(static_cast<double>(cdepth) - static_cast<double>(ndepth)) /
                            denom >= kSpeckleRelativeDepth) {
                        continue;  // a depth edge does not join components
                    }
                    visited[nidx] = 1;
                    stack.push_back(nidx);
                }
            }

            if (component.size() < min_pixels) {
                for (const std::size_t idx : component) {
                    out.depths[idx] = -1.0f;
                    out.confidence[idx] = 0.0f;
                    if (!out.flags.empty()) {
                        out.flags[idx] = 0U;  // the pixel is gone: so is its provenance
                    }
                    if (have_normals) {
                        out.normals[3 * idx + 0] = 0.0f;
                        out.normals[3 * idx + 1] = 0.0f;
                        out.normals[3 * idx + 2] = 0.0f;
                    }
                }
                rejected_speckle += component.size();
            }
        }
    }

    if (params.bilateral_radius > 0 && width > 0 && height > 0) {
        bilateral_smooth(out.depths, width, height, params.bilateral_radius);
    }

    if (stats != nullptr) {
        stats->input = input_valid;
        stats->supported = supported_total - rejected_speckle;
        stats->rejected_support = input_valid - supported_total;
        stats->rejected_speckle = rejected_speckle;
    }
    return out;
}

}  // namespace alphashape::stereo

