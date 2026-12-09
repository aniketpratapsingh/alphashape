#include "model/raster/writers/tile_pyramid.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include "base/utils/error.hpp"
#include "image/io/codec.hpp"
#include "image/io/write_formats.hpp"
#include "model/raster/reproject.hpp"

namespace alphashape {
namespace {

constexpr double kMercatorHalf = 20037508.342789244;
constexpr double kPi = 3.14159265358979323846;
constexpr int kMaxZoom = 24;
/// Largest top-level raster (cells) the pyramid will materialise.
constexpr double kMaxCells = 2.0e9;

std::string lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

/// One zoom level held in memory: a rectangle of tiles stored as a single raster
/// of (tiles_x * tile_size) x (tiles_y * tile_size) cells.
template <typename T>
struct Level {
    int z = 0;
    int tile_x0 = 0, tile_y0 = 0;
    int tiles_x = 0, tiles_y = 0;
    int channels = 1;
    std::vector<T> px;

    std::int64_t width(int ts) const { return static_cast<std::int64_t>(tiles_x) * ts; }
    std::int64_t height(int ts) const { return static_cast<std::int64_t>(tiles_y) * ts; }
};

/// The tile rectangle of the next-coarser level that covers `up`.
template <typename T>
void coarser_geometry(const Level<T>& up, Level<T>& out) {
    out.z = up.z - 1;
    out.channels = up.channels;
    out.tile_x0 = up.tile_x0 / 2;
    out.tile_y0 = up.tile_y0 / 2;
    out.tiles_x = (up.tile_x0 + up.tiles_x - 1) / 2 - out.tile_x0 + 1;
    out.tiles_y = (up.tile_y0 + up.tiles_y - 1) / 2 - out.tile_y0 + 1;
}

/// 2x2 area average. RGBA colours are weighted by alpha so a transparent cell
/// never darkens its neighbours.
Level<std::uint8_t> downsample(const Level<std::uint8_t>& up, int ts) {
    Level<std::uint8_t> out;
    coarser_geometry(up, out);
    const std::int64_t ow = out.width(ts);
    const std::int64_t oh = out.height(ts);
    const std::int64_t uw = up.width(ts);
    const std::int64_t uh = up.height(ts);
    out.px.assign(static_cast<std::size_t>(ow * oh) * 4U, 0);
    const std::int64_t gx0 = static_cast<std::int64_t>(out.tile_x0) * ts;
    const std::int64_t gy0 = static_cast<std::int64_t>(out.tile_y0) * ts;
    const std::int64_t ux0 = static_cast<std::int64_t>(up.tile_x0) * ts;
    const std::int64_t uy0 = static_cast<std::int64_t>(up.tile_y0) * ts;
    for (std::int64_t j = 0; j < oh; ++j) {
        for (std::int64_t i = 0; i < ow; ++i) {
            int sum_a = 0;
            int sum[3] = {0, 0, 0};
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const std::int64_t sx = 2 * (gx0 + i) + dx - ux0;
                    const std::int64_t sy = 2 * (gy0 + j) + dy - uy0;
                    if (sx < 0 || sy < 0 || sx >= uw || sy >= uh) {
                        continue;
                    }
                    const std::uint8_t* p = &up.px[static_cast<std::size_t>(sy * uw + sx) * 4U];
                    const int a = p[3];
                    sum_a += a;
                    for (int c = 0; c < 3; ++c) {
                        sum[c] += static_cast<int>(p[c]) * a;
                    }
                }
            }
            if (sum_a == 0) {
                continue;
            }
            std::uint8_t* q = &out.px[static_cast<std::size_t>(j * ow + i) * 4U];
            for (int c = 0; c < 3; ++c) {
                q[c] = static_cast<std::uint8_t>((sum[c] + sum_a / 2) / sum_a);
            }
            q[3] = static_cast<std::uint8_t>((sum_a + 2) / 4);
        }
    }
    return out;
}

/// 2x2 mean of the finite heights (NaN = no data).
Level<float> downsample(const Level<float>& up, int ts) {
    Level<float> out;
    coarser_geometry(up, out);
    const std::int64_t ow = out.width(ts);
    const std::int64_t oh = out.height(ts);
    const std::int64_t uw = up.width(ts);
    const std::int64_t uh = up.height(ts);
    out.px.assign(static_cast<std::size_t>(ow * oh), std::numeric_limits<float>::quiet_NaN());
    const std::int64_t gx0 = static_cast<std::int64_t>(out.tile_x0) * ts;
    const std::int64_t gy0 = static_cast<std::int64_t>(out.tile_y0) * ts;
    const std::int64_t ux0 = static_cast<std::int64_t>(up.tile_x0) * ts;
    const std::int64_t uy0 = static_cast<std::int64_t>(up.tile_y0) * ts;
    for (std::int64_t j = 0; j < oh; ++j) {
        for (std::int64_t i = 0; i < ow; ++i) {
            double total = 0.0;
            int count = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const std::int64_t sx = 2 * (gx0 + i) + dx - ux0;
                    const std::int64_t sy = 2 * (gy0 + j) + dy - uy0;
                    if (sx < 0 || sy < 0 || sx >= uw || sy >= uh) {
                        continue;
                    }
                    const float v = up.px[static_cast<std::size_t>(sy * uw + sx)];
                    if (std::isfinite(v)) {
                        total += static_cast<double>(v);
                        ++count;
                    }
                }
            }
            if (count > 0) {
                out.px[static_cast<std::size_t>(j * ow + i)] =
                    static_cast<float>(total / static_cast<double>(count));
            }
        }
    }
    return out;
}

/// Copies the ts x ts block of tile (tx, ty) of `level` into a packed buffer.
template <typename T>
std::vector<T> crop_tile(const Level<T>& level, int ts, int tx, int ty) {
    const std::size_t w = static_cast<std::size_t>(level.width(ts));
    const std::size_t ch = static_cast<std::size_t>(level.channels);
    const std::size_t ets = static_cast<std::size_t>(ts);
    std::vector<T> block(ets * ets * ch);
    for (std::size_t r = 0; r < ets; ++r) {
        const std::size_t src_row = static_cast<std::size_t>(ty) * ets + r;
        const std::size_t start = (src_row * w + static_cast<std::size_t>(tx) * ets) * ch;
        std::copy(level.px.begin() + static_cast<std::ptrdiff_t>(start),
                  level.px.begin() + static_cast<std::ptrdiff_t>(start + ets * ch),
                  block.begin() + static_cast<std::ptrdiff_t>(r * ets * ch));
    }
    return block;
}

bool tile_has_data(const std::vector<std::uint8_t>& rgba) {
    for (std::size_t i = 3; i < rgba.size(); i += 4) {
        if (rgba[i] != 0) {
            return true;
        }
    }
    return false;
}

bool tile_has_data(const std::vector<float>& heights) {
    for (const float v : heights) {
        if (std::isfinite(v)) {
            return true;
        }
    }
    return false;
}

std::vector<std::uint8_t> encode_tile(const std::vector<std::uint8_t>& rgba, int ts,
                                      const TileOptions& options) {
    if (options.format == TileFormat::Png) {
        return image_detail::png_encode_raw(ts, ts, 4, rgba.data());
    }
    std::vector<std::uint8_t> rgb(rgba.size() / 4U * 3U);
    for (std::size_t i = 0; i < rgba.size() / 4U; ++i) {
        rgb[i * 3U + 0U] = rgba[i * 4U + 0U];
        rgb[i * 3U + 1U] = rgba[i * 4U + 1U];
        rgb[i * 3U + 2U] = rgba[i * 4U + 2U];
    }
    return encode_jpeg_bytes(ts, ts, 3, rgb.data(), options.jpeg_quality);
}

std::vector<std::uint8_t> encode_tile(const std::vector<float>& heights, int ts,
                                      const TileOptions& /*options*/) {
    std::vector<std::uint8_t> rgba(heights.size() * 4U, 0);
    for (std::size_t i = 0; i < heights.size(); ++i) {
        if (!std::isfinite(heights[i])) {
            continue;
        }
        const std::uint32_t packed = terrain_rgb_encode(heights[i]);
        rgba[i * 4U + 0U] = static_cast<std::uint8_t>((packed >> 16U) & 0xFFU);
        rgba[i * 4U + 1U] = static_cast<std::uint8_t>((packed >> 8U) & 0xFFU);
        rgba[i * 4U + 2U] = static_cast<std::uint8_t>(packed & 0xFFU);
        rgba[i * 4U + 3U] = 255;
    }
    return image_detail::png_encode_raw(ts, ts, 4, rgba.data());
}

/// The value of a cell the source does not cover.
template <typename T>
T missing_cell() {
    if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::quiet_NaN();
    } else {
        return T{0};
    }
}

void validate_options(const TileOptions& options) {
    if (options.tile_size < 16 || options.tile_size > 4096) {
        throw ValueError("tile pyramid: tile_size must be 16..4096");
    }
    if (options.levels < 1) {
        throw ValueError("tile pyramid: levels must be at least 1");
    }
    if (options.max_zoom < -1 || options.max_zoom > kMaxZoom) {
        throw ValueError("tile pyramid: max_zoom must be -1 (automatic) or 0.." +
                         std::to_string(kMaxZoom));
    }
    if (options.jpeg_quality < 1 || options.jpeg_quality > 100) {
        throw ValueError("tile pyramid: jpeg_quality must be 1..100");
    }
}

/// The tile rectangle of zoom `z` that covers `bounds`, clamped to the matrix.
void tile_range(const TileScheme& scheme, int z, const TileBounds& bounds, int& x0, int& y0,
                int& nx, int& ny) {
    const double span = scheme.tile_span(z);
    const double eps = 1e-9;
    const double fx0 = std::floor((bounds.min_x - scheme.origin_x) / span + eps);
    const double fx1 = std::ceil((bounds.max_x - scheme.origin_x) / span - eps) - 1.0;
    const double fy0 = std::floor((scheme.origin_y - bounds.max_y) / span + eps);
    const double fy1 = std::ceil((scheme.origin_y - bounds.min_y) / span - eps) - 1.0;
    const double mw = static_cast<double>(scheme.matrix_width(z)) - 1.0;
    const double mh = static_cast<double>(scheme.matrix_height(z)) - 1.0;
    const double cx0 = std::clamp(fx0, 0.0, mw);
    const double cx1 = std::clamp(std::max(fx1, fx0), 0.0, mw);
    const double cy0 = std::clamp(fy0, 0.0, mh);
    const double cy1 = std::clamp(std::max(fy1, fy0), 0.0, mh);
    x0 = static_cast<int>(cx0);
    y0 = static_cast<int>(cy0);
    nx = static_cast<int>(cx1 - cx0) + 1;
    ny = static_cast<int>(cy1 - cy0) + 1;
}

void require_cells(std::int64_t tiles_x, std::int64_t tiles_y, int ts) {
    const double cells = static_cast<double>(tiles_x) * static_cast<double>(tiles_y) *
                         static_cast<double>(ts) * static_cast<double>(ts);
    if (cells > kMaxCells) {
        throw ValueError("tile pyramid: the highest zoom would need " +
                         std::to_string(static_cast<long long>(cells)) +
                         " cells; lower max_zoom or crop the raster");
    }
}

TileBounds grid_bounds(const RasterGrid& g) {
    TileBounds b;
    b.min_x = g.origin_x;
    b.max_x = g.origin_x + static_cast<double>(g.width) * g.pixel_size_x;
    b.max_y = g.origin_y;
    b.min_y = g.origin_y - static_cast<double>(g.height) * g.pixel_size_y;
    return b;
}

/// What a pyramid needs to know about the source, independent of its pixel type.
struct Plan {
    TileScheme scheme;
    int native_zoom = 0;  ///< the zoom the source is rasterised at
    int max_zoom = 0;     ///< the highest zoom written (<= native_zoom)
    TileBounds data_bounds;
};

Plan plan_source(const RasterGrid& grid, int src_epsg, const TileOptions& options) {
    if (grid.width <= 0 || grid.height <= 0 || !(grid.pixel_size_x > 0.0) ||
        !(grid.pixel_size_y > 0.0)) {
        throw ValueError("tile pyramid: the raster is empty");
    }
    if (std::abs(grid.pixel_size_x / grid.pixel_size_y - 1.0) > 1e-9) {
        throw ValueError("tile pyramid: the source profile needs square cells");
    }
    const int ts = options.tile_size;
    int zmax = 0;
    while (zmax < kMaxZoom &&
           (static_cast<std::int64_t>(ts) << zmax) < std::max(grid.width, grid.height)) {
        ++zmax;
    }
    Plan plan;
    plan.scheme.profile = TileProfile::Source;
    plan.scheme.epsg = src_epsg;
    plan.scheme.tile_size = ts;
    plan.scheme.origin_x = grid.origin_x;
    plan.scheme.origin_y = grid.origin_y;
    plan.scheme.span0 =
        static_cast<double>(ts) * grid.pixel_size_x * static_cast<double>(1LL << zmax);
    plan.native_zoom = zmax;
    plan.max_zoom = options.max_zoom >= 0 ? std::min(options.max_zoom, zmax) : zmax;
    plan.data_bounds = grid_bounds(grid);
    return plan;
}

#if defined(ALPHASHAPE_USE_PROJ)
TileScheme make_scheme(TileProfile profile, int tile_size) {
    TileScheme scheme;
    scheme.profile = profile;
    scheme.tile_size = tile_size;
    if (profile == TileProfile::Mercator) {
        scheme.epsg = 3857;
        scheme.origin_x = -kMercatorHalf;
        scheme.origin_y = kMercatorHalf;
        scheme.span0 = 2.0 * kMercatorHalf;
        scheme.matrix_width0 = 1;
        scheme.matrix_height0 = 1;
    } else if (profile == TileProfile::Geodetic) {
        scheme.epsg = 4326;
        scheme.origin_x = -180.0;
        scheme.origin_y = 90.0;
        scheme.span0 = 180.0;
        scheme.matrix_width0 = 2;
        scheme.matrix_height0 = 1;
    }
    return scheme;
}

/// Global profile: the grid the source maps to in the profile's CRS fixes the
/// native cell, hence the highest zoom.
Plan plan_global(const RasterGrid& grid, const crs::CoordinateSystem& src_crs,
                 const crs::CoordinateSystem& dst_crs, const TileOptions& options) {
    Plan plan;
    plan.scheme = make_scheme(options.profile, options.tile_size);
    const RasterGrid native = suggest_grid(grid, src_crs, dst_crs);
    int zmax = 0;
    if (options.max_zoom >= 0) {
        zmax = options.max_zoom;
    } else {
        const double ratio =
            plan.scheme.span0 / (static_cast<double>(options.tile_size) * native.pixel_size_x);
        zmax = static_cast<int>(std::ceil(std::log2(std::max(ratio, 1.0)) - 1e-9));
        zmax = std::clamp(zmax, 0, kMaxZoom);
    }
    plan.native_zoom = zmax;
    plan.max_zoom = zmax;
    plan.data_bounds = grid_bounds(native);
    return plan;
}
#endif

template <typename T>
PyramidInfo run_pyramid(const GeoRaster<T>& src, bool elevation, float nodata,
                        const std::optional<crs::CoordinateSystem>& src_crs, int src_epsg,
                        const TileOptions& options, const TileSink& sink) {
    validate_options(options);
    if (src.grid.width <= 0 || src.grid.height <= 0 ||
        src.data.size() != static_cast<std::size_t>(src.grid.width) *
                               static_cast<std::size_t>(src.grid.height) *
                               static_cast<std::size_t>(src.channels)) {
        throw ValueError("tile pyramid: the raster is empty or inconsistent");
    }
    const int ts = options.tile_size;
    Plan plan;
#if defined(ALPHASHAPE_USE_PROJ)
    crs::CoordinateSystem dst_crs;
    if (options.profile == TileProfile::Source) {
        plan = plan_source(src.grid, src_epsg, options);
    } else {
        if (!src_crs.has_value() || !src_crs->is_set() || src_crs->is_local()) {
            throw ValueError(
                "tile pyramid: the raster has no coordinate system, so it cannot be cut on a "
                "global tile matrix; use the source profile or georeference it");
        }
        dst_crs = crs::CoordinateSystem::from_epsg(
            options.profile == TileProfile::Mercator ? 3857 : 4326);
        plan = plan_global(src.grid, *src_crs, dst_crs, options);
    }
#else
    if (options.profile != TileProfile::Source) {
        throw Error(
            "tile pyramid: the global tile profiles need a build with PROJ "
            "(ALPHASHAPE_USE_PROJ=ON); use the source profile");
    }
    (void)src_crs;
    plan = plan_source(src.grid, src_epsg, options);
#endif

    Level<T> level;
    level.z = plan.native_zoom;
    level.channels = src.channels;
    tile_range(plan.scheme, plan.native_zoom, plan.data_bounds, level.tile_x0, level.tile_y0,
               level.tiles_x, level.tiles_y);
    require_cells(level.tiles_x, level.tiles_y, ts);
    const std::int64_t lw = level.width(ts);
    const std::int64_t lh = level.height(ts);
    const std::size_t ch = static_cast<std::size_t>(src.channels);
    level.px.assign(static_cast<std::size_t>(lw) * static_cast<std::size_t>(lh) * ch,
                    missing_cell<T>());

    if (options.profile == TileProfile::Source) {
        for (int r = 0; r < src.grid.height; ++r) {
            for (int c = 0; c < src.grid.width; ++c) {
                for (std::size_t k = 0; k < ch; ++k) {
                    T v = src.data[(static_cast<std::size_t>(r) *
                                        static_cast<std::size_t>(src.grid.width) +
                                    static_cast<std::size_t>(c)) *
                                       ch +
                                   k];
                    if constexpr (std::is_floating_point_v<T>) {
                        if (!std::isfinite(v) || v == nodata) {
                            v = missing_cell<T>();
                        }
                    }
                    level.px[(static_cast<std::size_t>(r) * static_cast<std::size_t>(lw) +
                              static_cast<std::size_t>(c)) *
                                 ch +
                             k] = v;
                }
            }
        }
    }
#if defined(ALPHASHAPE_USE_PROJ)
    else {
        RasterGrid target;
        target.width = static_cast<int>(lw);
        target.height = static_cast<int>(lh);
        target.pixel_size_x = plan.scheme.pixel_size(plan.native_zoom);
        target.pixel_size_y = target.pixel_size_x;
        const double span = plan.scheme.tile_span(plan.native_zoom);
        target.origin_x = plan.scheme.origin_x + static_cast<double>(level.tile_x0) * span;
        target.origin_y = plan.scheme.origin_y - static_cast<double>(level.tile_y0) * span;
        ReprojectOptions ro;
        ro.nodata_in = nodata;
        ro.nodata_out = nodata;
        GeoRaster<T> warped = reproject(src, *src_crs, dst_crs, target, ro);
        if constexpr (std::is_floating_point_v<T>) {
            for (std::size_t i = 0; i < warped.data.size(); ++i) {
                const float v = warped.data[i];
                level.px[i] = (std::isfinite(v) && v != nodata) ? v : missing_cell<T>();
            }
        } else {
            level.px = std::move(warped.data);
        }
    }
#endif
    (void)nodata;

    PyramidInfo info;
    info.scheme = plan.scheme;
    info.format = elevation ? TileFormat::Png : options.format;
    info.elevation = elevation;
    info.data_bounds = plan.data_bounds;
    info.max_zoom = plan.max_zoom;

    // Walk down from the native zoom; levels above the requested maximum are
    // built (they are the source of the finer averages) but not written.
    const int last_zoom = std::max(0, plan.max_zoom - options.levels + 1);
    std::vector<ZoomInfo> written;
    for (;;) {
        if (level.z <= plan.max_zoom) {
            ZoomInfo zi;
            zi.z = level.z;
            zi.tile_x0 = level.tile_x0;
            zi.tile_y0 = level.tile_y0;
            zi.tiles_x = level.tiles_x;
            zi.tiles_y = level.tiles_y;
            for (int ty = 0; ty < level.tiles_y; ++ty) {
                for (int tx = 0; tx < level.tiles_x; ++tx) {
                    const std::vector<T> block = crop_tile(level, ts, tx, ty);
                    if (!tile_has_data(block)) {
                        continue;
                    }
                    sink(level.z, level.tile_x0 + tx, level.tile_y0 + ty,
                         encode_tile(block, ts, options));
                    ++zi.tiles_written;
                }
            }
            info.tiles_written += zi.tiles_written;
            written.push_back(zi);
        }
        if (level.z <= last_zoom || level.z == 0) {
            break;
        }
        level = downsample(level, ts);
    }
    std::reverse(written.begin(), written.end());
    info.zooms = std::move(written);
    info.min_zoom = info.zooms.empty() ? last_zoom : info.zooms.front().z;
    return info;
}

}  // namespace

TileProfile parse_tile_profile(const std::string& name) {
    const std::string n = lower(name);
    if (n == "mercator" || n == "global-mercator" || n == "webmercator") {
        return TileProfile::Mercator;
    }
    if (n == "geodetic" || n == "global-geodetic") {
        return TileProfile::Geodetic;
    }
    if (n == "source" || n == "native") {
        return TileProfile::Source;
    }
    throw ValueError("unknown tile profile '" + name + "'; use mercator, geodetic or source");
}

TileFormat parse_tile_format(const std::string& name) {
    const std::string n = lower(name);
    if (n == "png") {
        return TileFormat::Png;
    }
    if (n == "jpeg" || n == "jpg") {
        return TileFormat::Jpeg;
    }
    throw ValueError("unknown tile format '" + name + "'; use png or jpeg");
}

const char* tile_extension(TileFormat format) {
    return format == TileFormat::Png ? "png" : "jpg";
}

const char* tile_mime_type(TileFormat format) {
    return format == TileFormat::Png ? "image/png" : "image/jpeg";
}

TileBounds tile_bounds(const TileScheme& scheme, int z, int x, int y) {
    const double span = scheme.tile_span(z);
    TileBounds b;
    b.min_x = scheme.origin_x + static_cast<double>(x) * span;
    b.max_x = b.min_x + span;
    b.max_y = scheme.origin_y - static_cast<double>(y) * span;
    b.min_y = b.max_y - span;
    return b;
}

TileBounds to_lon_lat(const TileScheme& scheme, const TileBounds& bounds) {
    if (scheme.profile == TileProfile::Geodetic) {
        return bounds;
    }
    if (scheme.profile != TileProfile::Mercator) {
        throw ValueError("tile pyramid: longitude/latitude bounds need a global profile");
    }
    const auto lon = [](double x) { return x / kMercatorHalf * 180.0; };
    const auto lat = [](double y) {
        return 180.0 / kPi * (2.0 * std::atan(std::exp(y / kMercatorHalf * kPi)) - kPi / 2.0);
    };
    TileBounds out;
    out.min_x = lon(bounds.min_x);
    out.max_x = lon(bounds.max_x);
    out.min_y = lat(bounds.min_y);
    out.max_y = lat(bounds.max_y);
    return out;
}

std::uint32_t terrain_rgb_encode(float height) {
    const double v = std::round((static_cast<double>(height) + 10000.0) * 10.0);
    return static_cast<std::uint32_t>(std::clamp(v, 0.0, 16777215.0));
}

float terrain_rgb_decode(std::uint32_t packed) {
    return static_cast<float>(-10000.0 + static_cast<double>(packed) * 0.1);
}

PyramidInfo write_tile_pyramid(const GeoRaster<std::uint8_t>& ortho,
                               const std::optional<crs::CoordinateSystem>& src_crs, int src_epsg,
                               const TileOptions& options, const TileSink& sink) {
    if (ortho.channels != 4) {
        throw ValueError("tile pyramid: an orthomosaic must be RGBA (4 channels)");
    }
    return run_pyramid(ortho, /*elevation=*/false, 0.0F, src_crs, src_epsg, options, sink);
}

PyramidInfo write_tile_pyramid(const GeoRaster<float>& dem, float nodata,
                               const std::optional<crs::CoordinateSystem>& src_crs, int src_epsg,
                               const TileOptions& options, const TileSink& sink) {
    if (dem.channels != 1) {
        throw ValueError("tile pyramid: an elevation raster must be single-band");
    }
    if (options.format == TileFormat::Jpeg) {
        throw ValueError(
            "tile pyramid: elevation tiles are lossless terrain-RGB PNG; jpeg would corrupt "
            "the heights");
    }
    return run_pyramid(dem, /*elevation=*/true, nodata, src_crs, src_epsg, options, sink);
}

}  // namespace alphashape
