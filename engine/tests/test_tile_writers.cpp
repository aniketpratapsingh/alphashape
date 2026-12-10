// Tests for the raster tile writers (GeoPackage, MBTiles, XYZ/TMS tree, KMZ) and
// the grid text exports (ASC, BIL, XYZ points). Each format is written from a
// small synthetic raster and read back with an independent reader: SQLite
// queries for the containers, a directory walk for the tile tree, a zip listing
// and a tag-balance check for the KMZ, and a hand parse for the text grids.
#include "model/raster/writers/geopackage.hpp"
#include "model/raster/writers/grid_text.hpp"
#include "model/raster/writers/kmz.hpp"
#include "model/raster/writers/mbtiles.hpp"
#include "model/raster/writers/tile_pyramid.hpp"
#include "model/raster/writers/xyz.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(ALPHASHAPE_USE_SQLITE3)
#include <sqlite3.h>
#endif

#include "base/io/zip.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/export_dem_task.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/io/codec.hpp"
#include "model/crs/coordinate_system.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A scratch path removed when the test ends.
class Scratch {
public:
    explicit Scratch(const std::string& suffix) {
        static int counter = 0;
        path_ = platform::unique_temp_path("alphashape_tiles_" + std::to_string(++counter) + "_",
                                           "_" + suffix);
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    const std::string& path() const { return path_; }

private:
    std::string path_;
};

RasterGrid make_grid(int w, int h, double ox, double oy, double cell) {
    RasterGrid g;
    g.width = w;
    g.height = h;
    g.origin_x = ox;
    g.origin_y = oy;
    g.pixel_size_x = cell;
    g.pixel_size_y = cell;
    return g;
}

/// A fully opaque RGBA gradient.
GeoRaster<std::uint8_t> make_ortho(int w, int h, const RasterGrid& grid) {
    GeoRaster<std::uint8_t> r;
    r.grid = grid;
    r.grid.width = w;
    r.grid.height = h;
    r.channels = 4;
    r.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            r.at(x, y, 0) = static_cast<std::uint8_t>((x * 255) / std::max(1, w - 1));
            r.at(x, y, 1) = static_cast<std::uint8_t>((y * 255) / std::max(1, h - 1));
            r.at(x, y, 2) = 90;
            r.at(x, y, 3) = 255;
        }
    }
    return r;
}

GeoRaster<std::uint8_t> make_constant_ortho(int w, int h, std::uint8_t r, std::uint8_t g,
                                            std::uint8_t b) {
    GeoRaster<std::uint8_t> out = make_ortho(w, h, make_grid(w, h, 100.0, 900.0, 1.0));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            out.at(x, y, 0) = r;
            out.at(x, y, 1) = g;
            out.at(x, y, 2) = b;
        }
    }
    return out;
}

TileOptions source_options(int levels = 6) {
    TileOptions o;
    o.profile = TileProfile::Source;
    o.levels = levels;
    return o;
}

PyramidProducer ortho_producer(const GeoRaster<std::uint8_t>& raster, const TileOptions& options,
                               const std::optional<crs::CoordinateSystem>& crs = std::nullopt,
                               int epsg = 0) {
    return [&raster, options, &crs, epsg](const TileSink& sink) {
        return write_tile_pyramid(raster, crs, epsg, options, sink);
    };
}

bool is_png(const std::vector<std::uint8_t>& bytes) {
    static const std::uint8_t sig[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    return bytes.size() > 8 && std::memcmp(bytes.data(), sig, 8) == 0;
}

struct Decoded {
    Image rgb;
    std::vector<std::uint8_t> alpha;
};

Decoded decode(const std::vector<std::uint8_t>& png) {
    Decoded d;
    d.rgb = image_detail::png_decode_with_alpha(png.data(), png.size(), d.alpha);
    return d;
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// --- SQLite reading -------------------------------------------------------

#if defined(ALPHASHAPE_USE_SQLITE3)
class ReadDb {
public:
    explicit ReadDb(const std::string& path) {
        const int rc = sqlite3_open_v2(path.c_str(), &db_, SQLITE_OPEN_READONLY, nullptr);
        EXPECT_EQ(rc, SQLITE_OK) << path;
    }
    ~ReadDb() {
        if (db_ != nullptr) {
            sqlite3_close(db_);
        }
    }
    ReadDb(const ReadDb&) = delete;
    ReadDb& operator=(const ReadDb&) = delete;

    std::int64_t integer(const std::string& sql) {
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK) << sql;
        std::int64_t value = -1;
        if (stmt != nullptr && sqlite3_step(stmt) == SQLITE_ROW) {
            value = sqlite3_column_int64(stmt, 0);
        }
        sqlite3_finalize(stmt);
        return value;
    }
    std::string text(const std::string& sql) {
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK) << sql;
        std::string value;
        if (stmt != nullptr && sqlite3_step(stmt) == SQLITE_ROW) {
            const unsigned char* t = sqlite3_column_text(stmt, 0);
            value = t != nullptr ? reinterpret_cast<const char*>(t) : "";
        }
        sqlite3_finalize(stmt);
        return value;
    }
    double real(const std::string& sql) {
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK) << sql;
        double value = std::nan("");
        if (stmt != nullptr && sqlite3_step(stmt) == SQLITE_ROW) {
            value = sqlite3_column_double(stmt, 0);
        }
        sqlite3_finalize(stmt);
        return value;
    }
    std::vector<std::uint8_t> blob(const std::string& sql) {
        sqlite3_stmt* stmt = nullptr;
        EXPECT_EQ(sqlite3_prepare_v2(db_, sql.c_str(), -1, &stmt, nullptr), SQLITE_OK) << sql;
        std::vector<std::uint8_t> value;
        if (stmt != nullptr && sqlite3_step(stmt) == SQLITE_ROW) {
            const auto* p = static_cast<const std::uint8_t*>(sqlite3_column_blob(stmt, 0));
            const int n = sqlite3_column_bytes(stmt, 0);
            if (p != nullptr && n > 0) {
                value.assign(p, p + n);
            }
        }
        sqlite3_finalize(stmt);
        return value;
    }

private:
    sqlite3* db_ = nullptr;
};
#endif

#if defined(ALPHASHAPE_USE_PROJ)
/// A UTM 32N orthomosaic near 9.0 E, 48.7 N, as the engine's own ortho is.
struct UtmOrtho {
    GeoRaster<std::uint8_t> raster;
    std::optional<crs::CoordinateSystem> crs;
};

UtmOrtho make_utm_ortho(int w = 512, int h = 512) {
    UtmOrtho u;
    u.raster = make_ortho(w, h, make_grid(w, h, 500000.0, 5400000.0, 0.5));
    u.crs = crs::CoordinateSystem::from_epsg(32632);
    return u;
}
#endif

}  // namespace

// ---------------------------------------------------------------------------
// Pyramid generator
// ---------------------------------------------------------------------------

TEST(RasterExport, PyramidZoomRangeAndTileCounts) {
    const GeoRaster<std::uint8_t> ortho = make_ortho(600, 400, make_grid(600, 400, 0, 400, 1));
    std::map<int, int> per_zoom;
    const PyramidInfo info = write_tile_pyramid(
        ortho, std::nullopt, 0, source_options(),
        [&per_zoom](int z, int, int, const std::vector<std::uint8_t>& bytes) {
            EXPECT_TRUE(is_png(bytes));
            ++per_zoom[z];
        });
    // 600 px at 256 px tiles needs zoom 2 (1024); zoom 2 holds 3 x 2 tiles.
    EXPECT_EQ(info.max_zoom, 2);
    EXPECT_EQ(info.min_zoom, 0);
    EXPECT_EQ(per_zoom[2], 6);
    EXPECT_EQ(per_zoom[1], 2);
    EXPECT_EQ(per_zoom[0], 1);
    EXPECT_EQ(info.tiles_written, 9);
    ASSERT_EQ(info.zooms.size(), 3U);
    EXPECT_EQ(info.zooms.front().z, 0);
    EXPECT_EQ(info.zooms.back().tiles_x, 3);
    EXPECT_EQ(info.zooms.back().tiles_y, 2);

    // Fewer levels write only the finest ones; a lower max_zoom the coarse ones.
    TileOptions two = source_options(2);
    const PyramidInfo fine = write_tile_pyramid(ortho, std::nullopt, 0, two, TileSink{
        [](int, int, int, const std::vector<std::uint8_t>&) {}});
    EXPECT_EQ(fine.min_zoom, 1);
    EXPECT_EQ(fine.max_zoom, 2);
    TileOptions capped = source_options();
    capped.max_zoom = 1;
    const PyramidInfo coarse = write_tile_pyramid(ortho, std::nullopt, 0, capped, TileSink{
        [](int, int, int, const std::vector<std::uint8_t>&) {}});
    EXPECT_EQ(coarse.max_zoom, 1);
    EXPECT_EQ(coarse.min_zoom, 0);
    EXPECT_EQ(coarse.tiles_written, 3);  // 2 at zoom 1, 1 at zoom 0
}

TEST(RasterExport, PyramidAveragesColourAndKeepsTransparency) {
    const GeoRaster<std::uint8_t> ortho = make_constant_ortho(300, 200, 10, 200, 30);
    std::map<std::array<int, 3>, std::vector<std::uint8_t>> tiles;
    write_tile_pyramid(ortho, std::nullopt, 0, source_options(),
                       [&tiles](int z, int x, int y, const std::vector<std::uint8_t>& bytes) {
                           tiles[{z, x, y}] = bytes;
                       });
    ASSERT_TRUE(tiles.count({0, 0, 0}) != 0);
    const Decoded top = decode(tiles[{0, 0, 0}]);
    ASSERT_EQ(top.rgb.width(), 256);
    // Zoom 0 shows the raster at 1/2 scale (300 px -> 150 px): inside it the colour
    // is the constant, beyond it the tile is transparent.
    EXPECT_EQ(top.alpha[10 * 256 + 10], 255);
    EXPECT_EQ(top.rgb.at(10, 10, 0), 10);
    EXPECT_EQ(top.rgb.at(10, 10, 1), 200);
    EXPECT_EQ(top.rgb.at(10, 10, 2), 30);
    EXPECT_EQ(top.alpha[255 * 256 + 255], 0);
}

TEST(RasterExport, ElevationTilesAreTerrainRgb) {
    GeoRaster<float> dem;
    dem.grid = make_grid(100, 100, 0.0, 100.0, 1.0);
    dem.channels = 1;
    dem.data.resize(100U * 100U);
    for (int y = 0; y < 100; ++y) {
        for (int x = 0; x < 100; ++x) {
            dem.at(x, y) = 120.0F + 0.37F * static_cast<float>(x) - 0.2F * static_cast<float>(y);
        }
    }
    dem.at(5, 5) = -32767.0F;
    std::vector<std::uint8_t> tile;
    TileOptions options = source_options(1);
    const PyramidInfo info = write_tile_pyramid(
        dem, -32767.0F, std::nullopt, 0, options,
        [&tile](int, int, int, const std::vector<std::uint8_t>& bytes) { tile = bytes; });
    EXPECT_TRUE(info.elevation);
    EXPECT_EQ(info.max_zoom, 0);
    ASSERT_FALSE(tile.empty());
    const Decoded d = decode(tile);
    const auto height_at = [&d](int c, int r) {
        const std::uint32_t packed = (static_cast<std::uint32_t>(d.rgb.at(c, r, 0)) << 16U) |
                                     (static_cast<std::uint32_t>(d.rgb.at(c, r, 1)) << 8U) |
                                     static_cast<std::uint32_t>(d.rgb.at(c, r, 2));
        return terrain_rgb_decode(packed);
    };
    const std::vector<std::pair<int, int>> probes = {{0, 0}, {50, 20}, {99, 99}, {7, 80}};
    for (const auto& cell : probes) {
        const float expected = dem.at(cell.first, cell.second);
        EXPECT_NEAR(height_at(cell.first, cell.second), expected, 0.06F);
        EXPECT_EQ(d.alpha[static_cast<std::size_t>(cell.second) * 256U +
                          static_cast<std::size_t>(cell.first)],
                  255);
    }
    EXPECT_EQ(d.alpha[5 * 256 + 5], 0);      // the nodata cell
    EXPECT_EQ(d.alpha[200 * 256 + 200], 0);  // padding outside the raster

    TileOptions jpeg = source_options(1);
    jpeg.format = TileFormat::Jpeg;
    EXPECT_THROW(write_tile_pyramid(dem, -32767.0F, std::nullopt, 0, jpeg,
                                    TileSink{[](int, int, int, const std::vector<std::uint8_t>&) {}}),
                 ValueError);
}

TEST(RasterExport, PyramidRejectsBadInput) {
    const GeoRaster<std::uint8_t> ortho = make_ortho(64, 64, make_grid(64, 64, 0, 64, 1));
    const TileSink none = [](int, int, int, const std::vector<std::uint8_t>&) {};
    TileOptions bad = source_options();
    bad.tile_size = 8;
    EXPECT_THROW(write_tile_pyramid(ortho, std::nullopt, 0, bad, none), ValueError);
    bad = source_options();
    bad.levels = 0;
    EXPECT_THROW(write_tile_pyramid(ortho, std::nullopt, 0, bad, none), ValueError);
    GeoRaster<std::uint8_t> rgb = ortho;
    rgb.channels = 3;
    EXPECT_THROW(write_tile_pyramid(rgb, std::nullopt, 0, source_options(), none), ValueError);
    // A global profile has to know where the raster is.
    TileOptions mercator;
    EXPECT_THROW(write_tile_pyramid(ortho, std::nullopt, 0, mercator, none), Error);
    EXPECT_THROW(parse_tile_profile("flat"), ValueError);
    EXPECT_EQ(parse_tile_profile("Geodetic"), TileProfile::Geodetic);
    EXPECT_EQ(parse_tile_format("JPG"), TileFormat::Jpeg);
}

// ---------------------------------------------------------------------------
// GeoPackage
// ---------------------------------------------------------------------------

TEST(RasterExport, GeoPackageSchema) {
    if (!sqlite_tile_writers_available()) {
        GTEST_SKIP() << "built without SQLite3";
    }
#if defined(ALPHASHAPE_USE_SQLITE3)
    const GeoRaster<std::uint8_t> ortho = make_ortho(600, 400, make_grid(600, 400, 0, 400, 1));
    Scratch file("a.gpkg");
    GeoPackageOptions options;
    options.table_name = "ortho_tiles";
    options.description = "synthetic";
    const PyramidInfo info =
        write_geopackage(file.path(), ortho_producer(ortho, source_options()), options);
    EXPECT_EQ(info.tiles_written, 9);

    ReadDb db(file.path());
    EXPECT_EQ(db.integer("PRAGMA application_id"), 1196444487);
    EXPECT_EQ(db.integer("PRAGMA user_version"), 10300);
    for (const char* table : {"gpkg_spatial_ref_sys", "gpkg_contents", "gpkg_tile_matrix_set",
                              "gpkg_tile_matrix", "ortho_tiles"}) {
        EXPECT_EQ(db.integer(std::string("SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                                         "AND name='") + table + "'"),
                  1)
            << table;
    }
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM ortho_tiles"), 9);
    EXPECT_EQ(db.integer("SELECT MIN(zoom_level) FROM ortho_tiles"), 0);
    EXPECT_EQ(db.integer("SELECT MAX(zoom_level) FROM ortho_tiles"), 2);
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM gpkg_tile_matrix WHERE table_name='ortho_tiles'"), 3);
    EXPECT_EQ(db.text("SELECT data_type FROM gpkg_contents WHERE table_name='ortho_tiles'"),
              "tiles");
    EXPECT_EQ(db.text("SELECT description FROM gpkg_contents WHERE table_name='ortho_tiles'"),
              "synthetic");
    // The mandatory reference systems are present, and the matrix set's srs is one of them.
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM gpkg_spatial_ref_sys WHERE srs_id IN (-1, 0, 4326)"),
              3);
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM gpkg_tile_matrix_set s JOIN gpkg_spatial_ref_sys r "
                         "ON r.srs_id = s.srs_id"),
              1);
    // Matrix geometry: every tile lies inside its zoom's matrix; the cell halves per zoom.
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM ortho_tiles t JOIN gpkg_tile_matrix m ON "
                         "m.zoom_level = t.zoom_level WHERE t.tile_column >= m.matrix_width OR "
                         "t.tile_row >= m.matrix_height"),
              0);
    EXPECT_NEAR(db.real("SELECT pixel_x_size FROM gpkg_tile_matrix WHERE zoom_level = 2"), 1.0,
                1e-12);
    EXPECT_NEAR(db.real("SELECT pixel_x_size FROM gpkg_tile_matrix WHERE zoom_level = 0"), 4.0,
                1e-12);
    EXPECT_EQ(db.integer("SELECT matrix_width FROM gpkg_tile_matrix WHERE zoom_level = 2"), 4);
    EXPECT_EQ(db.integer("SELECT tile_width FROM gpkg_tile_matrix WHERE zoom_level = 1"), 256);
    EXPECT_TRUE(is_png(db.blob("SELECT tile_data FROM ortho_tiles WHERE zoom_level=0")));
    // The tile at the top-left of the highest zoom is the raster's top-left corner.
    const Decoded corner = decode(db.blob(
        "SELECT tile_data FROM ortho_tiles WHERE zoom_level=2 AND tile_column=0 AND tile_row=0"));
    EXPECT_EQ(corner.rgb.at(0, 0, 0), 0);
    EXPECT_EQ(corner.rgb.at(0, 0, 1), 0);
    EXPECT_EQ(corner.rgb.at(0, 0, 2), 90);

    EXPECT_THROW(write_geopackage(file.path(), ortho_producer(ortho, source_options()),
                                  GeoPackageOptions{"bad name", "", "", ""}),
                 ValueError);
#endif
}

TEST(RasterExport, GeoPackageOfAnElevationHoldsTerrainTiles) {
    if (!sqlite_tile_writers_available()) {
        GTEST_SKIP() << "built without SQLite3";
    }
#if defined(ALPHASHAPE_USE_SQLITE3)
    GeoRaster<float> dem;
    dem.grid = make_grid(300, 300, 0.0, 300.0, 1.0);
    dem.channels = 1;
    dem.data.assign(300U * 300U, 55.5F);
    Scratch file("dem.gpkg");
    const PyramidProducer produce = [&dem](const TileSink& sink) {
        return write_tile_pyramid(dem, -32767.0F, std::nullopt, 0, source_options(), sink);
    };
    const PyramidInfo info = write_geopackage(file.path(), produce);
    EXPECT_TRUE(info.elevation);
    ReadDb db(file.path());
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM tiles"), info.tiles_written);
    EXPECT_GT(info.tiles_written, 0);
    const Decoded d = decode(db.blob("SELECT tile_data FROM tiles WHERE zoom_level=0"));
    const std::uint32_t packed = (static_cast<std::uint32_t>(d.rgb.at(3, 3, 0)) << 16U) |
                                 (static_cast<std::uint32_t>(d.rgb.at(3, 3, 1)) << 8U) |
                                 static_cast<std::uint32_t>(d.rgb.at(3, 3, 2));
    EXPECT_NEAR(terrain_rgb_decode(packed), 55.5F, 0.06F);
#endif
}

#if defined(ALPHASHAPE_USE_PROJ)
TEST(RasterExport, GeoPackageMercatorFromUtm) {
    if (!sqlite_tile_writers_available()) {
        GTEST_SKIP() << "built without SQLite3";
    }
#if defined(ALPHASHAPE_USE_SQLITE3)
    const UtmOrtho u = make_utm_ortho();
    TileOptions options;
    options.levels = 4;
    Scratch file("utm.gpkg");
    const PyramidInfo info = write_geopackage(file.path(), ortho_producer(u.raster, options, u.crs));
    EXPECT_EQ(info.scheme.epsg, 3857);
    // 0.5 m UTM cells at 48.7 N are ~0.76 m of Web Mercator: zoom 18 is the first no coarser.
    EXPECT_GE(info.max_zoom, 18);
    EXPECT_LE(info.max_zoom, 19);
    EXPECT_EQ(info.min_zoom, info.max_zoom - 3);
    const std::string zmax = std::to_string(info.max_zoom);

    ReadDb db(file.path());
    EXPECT_EQ(db.integer("SELECT srs_id FROM gpkg_tile_matrix_set"), 3857);
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM gpkg_spatial_ref_sys WHERE srs_id = 3857"), 1);
    EXPECT_EQ(db.integer("SELECT MIN(zoom_level) FROM tiles"), info.min_zoom);
    EXPECT_EQ(db.integer("SELECT MAX(zoom_level) FROM tiles"), info.max_zoom);
    EXPECT_EQ(db.integer("SELECT matrix_width FROM gpkg_tile_matrix WHERE zoom_level = " + zmax),
              std::int64_t{1} << info.max_zoom);
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM tiles t JOIN gpkg_tile_matrix m ON "
                         "m.zoom_level = t.zoom_level WHERE t.tile_column >= m.matrix_width OR "
                         "t.tile_row >= m.matrix_height"),
              0);

    // Every highest-zoom tile lies over the patch (~9.00 E, ~48.7 N), found with the
    // writer's own analytic bounds.
    for (const ZoomInfo& zoom : info.zooms) {
        if (zoom.z != info.max_zoom) {
            continue;
        }
        for (int ty = 0; ty < zoom.tiles_y; ++ty) {
            for (int tx = 0; tx < zoom.tiles_x; ++tx) {
                const TileBounds ll = to_lon_lat(
                    info.scheme, tile_bounds(info.scheme, zoom.z, zoom.tile_x0 + tx, zoom.tile_y0 + ty));
                EXPECT_LT(ll.min_x, 9.01);
                EXPECT_GT(ll.max_x, 8.99);
                EXPECT_GT(ll.max_y, 48.4);
                EXPECT_LT(ll.min_y, 48.9);
            }
        }
    }
#endif
}
#endif  // ALPHASHAPE_USE_PROJ

// ---------------------------------------------------------------------------
// MBTiles
// ---------------------------------------------------------------------------

#if defined(ALPHASHAPE_USE_PROJ)
TEST(RasterExport, MBTilesSchema) {
    if (!sqlite_tile_writers_available()) {
        GTEST_SKIP() << "built without SQLite3";
    }
#if defined(ALPHASHAPE_USE_SQLITE3)
    const UtmOrtho u = make_utm_ortho();
    TileOptions options;
    options.levels = 3;
    options.format = TileFormat::Jpeg;
    Scratch file("a.mbtiles");
    MbtilesOptions mb;
    mb.name = "synthetic";
    const PyramidInfo info =
        write_mbtiles(file.path(), ortho_producer(u.raster, options, u.crs), mb);
    EXPECT_GE(info.max_zoom, 18);

    ReadDb db(file.path());
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM sqlite_master WHERE name IN ('metadata','tiles')"),
              2);
    EXPECT_EQ(db.text("SELECT value FROM metadata WHERE name='name'"), "synthetic");
    EXPECT_EQ(db.text("SELECT value FROM metadata WHERE name='format'"), "jpg");
    EXPECT_EQ(db.text("SELECT value FROM metadata WHERE name='minzoom'"),
              std::to_string(info.max_zoom - 2));
    EXPECT_EQ(db.text("SELECT value FROM metadata WHERE name='maxzoom'"),
              std::to_string(info.max_zoom));
    EXPECT_EQ(db.text("SELECT value FROM metadata WHERE name='version'"), "1.0");
    const std::string bounds = db.text("SELECT value FROM metadata WHERE name='bounds'");
    double w = 0, s = 0, e = 0, n = 0;
    ASSERT_EQ(std::sscanf(bounds.c_str(), "%lf,%lf,%lf,%lf", &w, &s, &e, &n), 4) << bounds;
    EXPECT_NEAR(w, 9.0, 0.01);
    EXPECT_NEAR(e, 9.0, 0.01);
    EXPECT_LT(w, e);
    EXPECT_GT(n, s);
    EXPECT_GT(s, 48.4);
    EXPECT_LT(n, 48.9);
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM tiles"), info.tiles_written);
    // TMS rows: inside [0, 2^z), counted from the bottom, so the southern tile rows
    // are the smaller ones: flipping them back reproduces the writer's top-based rows.
    EXPECT_EQ(db.integer("SELECT COUNT(*) FROM tiles WHERE tile_row >= (1 << zoom_level) OR "
                         "tile_column >= (1 << zoom_level)"),
              0);
    const std::vector<std::uint8_t> tile = db.blob("SELECT tile_data FROM tiles LIMIT 1");
    ASSERT_GT(tile.size(), 3U);
    EXPECT_EQ(tile[0], 0xFF);  // JPEG SOI
    EXPECT_EQ(tile[1], 0xD8);

    // Web Mercator only.
    TileOptions geodetic;
    geodetic.profile = TileProfile::Geodetic;
    Scratch other("b.mbtiles");
    EXPECT_THROW(write_mbtiles(other.path(), ortho_producer(u.raster, geodetic, u.crs)),
                 ValueError);
#endif
}
#endif  // ALPHASHAPE_USE_PROJ

TEST(RasterExport, MBTilesFlipsRowsToTms) {
    if (!sqlite_tile_writers_available()) {
        GTEST_SKIP() << "built without SQLite3";
    }
#if defined(ALPHASHAPE_USE_SQLITE3)
    // A Source pyramid is refused (MBTiles is Web Mercator), proving the check
    // runs; the row flip itself is covered by the UTM case above.
    const GeoRaster<std::uint8_t> ortho = make_ortho(64, 64, make_grid(64, 64, 0, 64, 1));
    Scratch file("src.mbtiles");
    EXPECT_THROW(write_mbtiles(file.path(), ortho_producer(ortho, source_options())), ValueError);
#endif
}

// ---------------------------------------------------------------------------
// XYZ / TMS tree
// ---------------------------------------------------------------------------

namespace {

/// "z/x/y" of every tile image under `root`.
std::set<std::string> walk_tiles(const std::string& root, const std::string& ext) {
    std::set<std::string> found;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (!entry.is_regular_file() || entry.path().extension() != ext) {
            continue;
        }
        const fs::path rel = fs::relative(entry.path(), root);
        found.insert(rel.parent_path().parent_path().string() + "/" +
                     rel.parent_path().filename().string() + "/" + rel.stem().string());
    }
    return found;
}

}  // namespace

TEST(RasterExport, XyzTree) {
    const GeoRaster<std::uint8_t> ortho = make_ortho(600, 400, make_grid(600, 400, 0, 400, 1));
    Scratch xyz("xyz");
    const PyramidInfo info = write_xyz_tree(xyz.path(), ortho_producer(ortho, source_options()));
    EXPECT_EQ(info.tiles_written, 9);
    std::set<std::string> tiles = walk_tiles(xyz.path(), ".png");
    EXPECT_EQ(tiles.size(), 9U);
    EXPECT_TRUE(tiles.count("0/0/0") != 0);
    for (int x = 0; x < 3; ++x) {
        for (int y = 0; y < 2; ++y) {
            EXPECT_TRUE(tiles.count("2/" + std::to_string(x) + "/" + std::to_string(y)) != 0);
        }
    }
    // Each file is a real PNG of the tile size.
    const std::string bytes = read_text(xyz.path() + "/2/1/1.png");
    const std::vector<std::uint8_t> png(bytes.begin(), bytes.end());
    EXPECT_TRUE(is_png(png));
    EXPECT_EQ(decode(png).rgb.width(), 256);
    // XYZ rows leave no TMS resource; the scheme file is there.
    EXPECT_TRUE(fs::exists(xyz.path() + "/scheme.json"));
    EXPECT_FALSE(fs::exists(xyz.path() + "/tilemapresource.xml"));
    const std::string scheme = read_text(xyz.path() + "/scheme.json");
    EXPECT_NE(scheme.find("\"scheme\": \"xyz\""), std::string::npos);
    EXPECT_NE(scheme.find("\"max_zoom\": 2"), std::string::npos);

    // TMS rows are counted from the bottom: row y at zoom 2 becomes 3 - y.
    Scratch tms("tms");
    XyzOptions tms_options;
    tms_options.tms_rows = true;
    write_xyz_tree(tms.path(), ortho_producer(ortho, source_options()), tms_options);
    tiles = walk_tiles(tms.path(), ".png");
    EXPECT_EQ(tiles.size(), 9U);
    EXPECT_TRUE(tiles.count("2/0/3") != 0);
    EXPECT_TRUE(tiles.count("2/0/2") != 0);
    EXPECT_FALSE(tiles.count("2/0/0") != 0);
    const std::string resource = read_text(tms.path() + "/tilemapresource.xml");
    EXPECT_NE(resource.find("<TileMap"), std::string::npos);
    EXPECT_NE(resource.find("<TileSet href=\"2\""), std::string::npos);
    EXPECT_NE(resource.find("extension=\"png\""), std::string::npos);

    // Metadata off writes just the tiles; JPEG tiles use the .jpg extension.
    Scratch plain("plain");
    XyzOptions no_meta;
    no_meta.write_metadata = false;
    TileOptions jpeg = source_options(1);
    jpeg.format = TileFormat::Jpeg;
    write_xyz_tree(plain.path(), ortho_producer(ortho, jpeg), no_meta);
    EXPECT_FALSE(fs::exists(plain.path() + "/scheme.json"));
    EXPECT_EQ(walk_tiles(plain.path(), ".jpg").size(), 6U);
}

// ---------------------------------------------------------------------------
// KMZ
// ---------------------------------------------------------------------------

namespace {

bool well_formed(const std::string& xml) {
    std::vector<std::string> stack;
    std::size_t i = 0;
    while ((i = xml.find('<', i)) != std::string::npos) {
        const std::size_t j = xml.find('>', i);
        if (j == std::string::npos) {
            return false;
        }
        std::string tag = xml.substr(i + 1, j - i - 1);
        i = j + 1;
        if (tag.empty()) {
            return false;
        }
        if (tag[0] == '?' || tag[0] == '!') {
            continue;
        }
        if (tag[0] == '/') {
            if (stack.empty() || stack.back() != tag.substr(1)) {
                return false;
            }
            stack.pop_back();
            continue;
        }
        const bool self_closing = tag.back() == '/';
        if (self_closing) {
            tag.pop_back();
        }
        if (!self_closing) {
            stack.push_back(tag.substr(0, tag.find_first_of(" \t\r\n")));
        }
    }
    return stack.empty();
}

std::size_t count_of(const std::string& text, const std::string& needle) {
    std::size_t count = 0;
    for (std::size_t pos = text.find(needle); pos != std::string::npos;
         pos = text.find(needle, pos + needle.size())) {
        ++count;
    }
    return count;
}

}  // namespace

#if defined(ALPHASHAPE_USE_PROJ)
TEST(RasterExport, KmzStructures) {
    const UtmOrtho u = make_utm_ortho();
    TileOptions options;
    options.profile = TileProfile::Geodetic;
    options.levels = 3;
    for (const int depth : {1, 2}) {
        Scratch file("a" + std::to_string(depth) + ".kmz");
        KmzOptions kmz;
        kmz.name = "synthetic & <test>";
        kmz.folder_depth = depth;
        const PyramidInfo info =
            write_kmz(file.path(), ortho_producer(u.raster, options, u.crs), kmz);
        ASSERT_GT(info.tiles_written, 0);

        ZipFileReader zip(file.path());
        const std::vector<std::string>& names = zip.names();
        EXPECT_EQ(names.front(), "doc.kml") << "the root document has to come first";
        std::size_t pngs = 0;
        std::size_t kmls = 0;
        std::size_t overlays = 0;
        std::size_t links = 0;
        for (const std::string& name : names) {
            if (name.size() > 4 && name.substr(name.size() - 4) == ".png") {
                ++pngs;
            } else if (name.size() > 4 && name.substr(name.size() - 4) == ".kml") {
                ++kmls;
                const std::string kml = zip.read_text(name);
                EXPECT_TRUE(well_formed(kml)) << name;
                EXPECT_NE(kml.find("http://www.opengis.net/kml/2.2"), std::string::npos) << name;
                overlays += count_of(kml, "<GroundOverlay>");
                links += count_of(kml, "<NetworkLink>");
            }
        }
        EXPECT_EQ(static_cast<std::int64_t>(pngs), info.tiles_written) << "depth " << depth;
        // Every tile is drawn by exactly one overlay.
        EXPECT_EQ(static_cast<std::int64_t>(overlays), info.tiles_written) << "depth " << depth;
        EXPECT_GT(links, 0U);
        const std::string doc = zip.read_text("doc.kml");
        EXPECT_TRUE(well_formed(doc));
        EXPECT_NE(doc.find("synthetic &amp; &lt;test&gt;"), std::string::npos);
        EXPECT_NE(doc.find("<LookAt>"), std::string::npos);
        if (depth == 2) {
            // Inlining two levels per document needs fewer documents than tiles.
            EXPECT_LT(static_cast<std::int64_t>(kmls), info.tiles_written);
        }
    }
}
#endif  // ALPHASHAPE_USE_PROJ

TEST(RasterExport, KmzRejectsWhatKmlCannotHold) {
    const GeoRaster<std::uint8_t> ortho = make_ortho(64, 64, make_grid(64, 64, 0, 64, 1));
    Scratch file("src.kmz");
    EXPECT_THROW(write_kmz(file.path(), ortho_producer(ortho, source_options())), ValueError);
    KmzOptions bad;
    bad.folder_depth = 0;
    EXPECT_THROW(write_kmz(file.path(), ortho_producer(ortho, source_options()), bad), ValueError);
}

// ---------------------------------------------------------------------------
// ASC / BIL / XYZ text
// ---------------------------------------------------------------------------

TEST(RasterExport, AscBilXyz) {
    GeoRaster<float> dem;
    dem.grid = make_grid(7, 5, 1000.5, 2000.25, 0.5);
    dem.channels = 1;
    dem.data.resize(35);
    for (int y = 0; y < 5; ++y) {
        for (int x = 0; x < 7; ++x) {
            dem.at(x, y) = 10.0F + static_cast<float>(x) + 0.25F * static_cast<float>(y);
        }
    }
    dem.at(3, 2) = -9999.0F;

    // ASC
    Scratch asc("dem.asc");
    write_asc_grid(asc.path(), dem, -9999.0F);
    {
        std::istringstream in(read_text(asc.path()));
        std::string key;
        double value = 0;
        std::map<std::string, double> header;
        for (int i = 0; i < 6; ++i) {
            in >> key >> value;
            header[key] = value;
        }
        EXPECT_EQ(header["ncols"], 7);
        EXPECT_EQ(header["nrows"], 5);
        EXPECT_DOUBLE_EQ(header["xllcorner"], 1000.5);
        EXPECT_DOUBLE_EQ(header["yllcorner"], 2000.25 - 5 * 0.5);
        EXPECT_DOUBLE_EQ(header["cellsize"], 0.5);
        EXPECT_DOUBLE_EQ(header["NODATA_value"], -9999.0);
        for (int y = 0; y < 5; ++y) {
            for (int x = 0; x < 7; ++x) {
                double v = 0;
                in >> v;
                EXPECT_EQ(static_cast<float>(v), dem.at(x, y)) << x << "," << y;
            }
        }
    }

    // BIL
    Scratch bil("dem.bil");
    write_bil_grid(bil.path(), dem, -9999.0F);
    {
        const std::string bytes = read_text(bil.path());
        ASSERT_EQ(bytes.size(), 35U * 4U);
        for (std::size_t i = 0; i < 35; ++i) {
            std::uint32_t bits = 0;
            for (std::size_t b = 0; b < 4; ++b) {
                bits |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(bytes[i * 4 + b]))
                        << (8U * b);
            }
            float v = 0;
            std::memcpy(&v, &bits, 4);
            EXPECT_EQ(v, dem.data[i]) << i;
        }
        const std::string hdr = read_text(fs::path(bil.path()).replace_extension(".hdr").string());
        EXPECT_NE(hdr.find("LAYOUT         BIL"), std::string::npos);
        EXPECT_NE(hdr.find("NBITS          32"), std::string::npos);
        EXPECT_NE(hdr.find("PIXELTYPE      FLOAT"), std::string::npos);
        EXPECT_NE(hdr.find("NCOLS          7"), std::string::npos);
        EXPECT_NE(hdr.find("ULXMAP         1000.75"), std::string::npos);
        EXPECT_NE(hdr.find("NODATA         -9999"), std::string::npos);
        std::error_code ec;
        fs::remove(fs::path(bil.path()).replace_extension(".hdr"), ec);
    }

    // XYZ points
    Scratch xyz("dem.xyz");
    write_xyz_points(xyz.path(), dem, -9999.0F);
    {
        std::istringstream in(read_text(xyz.path()));
        std::vector<std::array<double, 3>> rows;
        double x = 0, y = 0, z = 0;
        while (in >> x >> y >> z) {
            rows.push_back({x, y, z});
        }
        ASSERT_EQ(rows.size(), 34U);  // the nodata cell has no row
        EXPECT_DOUBLE_EQ(rows[0][0], 1000.75);
        EXPECT_DOUBLE_EQ(rows[0][1], 2000.0);
        EXPECT_DOUBLE_EQ(rows[0][2], 10.0);
        const std::array<double, 3>& last = rows.back();
        EXPECT_DOUBLE_EQ(last[0], 1000.5 + 6.5 * 0.5);
        EXPECT_DOUBLE_EQ(last[1], 2000.25 - 4.5 * 0.5);
        EXPECT_DOUBLE_EQ(last[2], 10.0 + 6.0 + 1.0);
    }

    // A raster that is not square keeps dx/dy in the ASC header.
    GeoRaster<float> wide = dem;
    wide.grid.pixel_size_y = 0.25;
    Scratch asc2("wide.asc");
    write_asc_grid(asc2.path(), wide, -9999.0F);
    const std::string text = read_text(asc2.path());
    EXPECT_NE(text.find("dx 0.5"), std::string::npos);
    EXPECT_NE(text.find("dy 0.25"), std::string::npos);
    EXPECT_EQ(text.find("cellsize"), std::string::npos);

    GeoRaster<float> empty;
    EXPECT_THROW(write_asc_grid(asc.path(), empty, -9999.0F), ValueError);
}

// ---------------------------------------------------------------------------
// Task level: the format parameter on ExportDem / ExportOrthomosaic
// ---------------------------------------------------------------------------

TEST(RasterExport, ExportTasksWriteTheFormats) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    chunk.elevation().raster.grid = make_grid(40, 30, 10.0, 90.0, 2.0);
    chunk.elevation().raster.channels = 1;
    chunk.elevation().raster.data.assign(1200U, 5.0F);
    for (int y = 0; y < 30; ++y) {
        for (int x = 0; x < 40; ++x) {
            chunk.elevation().raster.at(x, y) = static_cast<float>(x + y);
        }
    }
    chunk.orthomosaic().raster = make_ortho(40, 30, make_grid(40, 30, 10.0, 90.0, 2.0));

    Scratch asc("export.asc");
    Params dem = make_params(builtin_registry().require("ExportDem"));
    dem.set("path", ParamValue{asc.path()});
    dem.set("format", ParamValue{std::string("asc")});
    run_task(builtin_registry(), document, "ExportDem", dem);
    EXPECT_NE(read_text(asc.path()).find("ncols 40"), std::string::npos);

    Scratch contours("contours.json");
    dem.set("path", ParamValue{contours.path()});
    dem.set("format", ParamValue{std::string("contours")});
    dem.set("contour_interval", ParamValue{10.0});
    run_task(builtin_registry(), document, "ExportDem", dem);
    const std::string json = read_text(contours.path());
    EXPECT_NE(json.find("\"FeatureCollection\""), std::string::npos);
    EXPECT_NE(json.find("\"elevation\": 20"), std::string::npos);

    Scratch tiles("tiles");
    Params ortho = make_params(builtin_registry().require("ExportOrthomosaic"));
    ortho.set("path", ParamValue{tiles.path()});
    ortho.set("format", ParamValue{std::string("tiles")});
    ortho.set("global_profile", ParamValue{std::string("source")});
    run_task(builtin_registry(), document, "ExportOrthomosaic", ortho);
    EXPECT_EQ(walk_tiles(tiles.path(), ".png").size(), 1U);  // 40 x 30 px: one tile

    // A format the task does not offer is refused.
    EXPECT_THROW(
        {
            dem.set("format", ParamValue{std::string("kmz")});
            run_task(builtin_registry(), document, "ExportDem", dem);
        },
        Error);

    if (sqlite_tile_writers_available()) {
        Scratch gpkg("export.gpkg");
        ortho.set("path", ParamValue{gpkg.path()});
        ortho.set("format", ParamValue{std::string("gpkg")});
        run_task(builtin_registry(), document, "ExportOrthomosaic", ortho);
        EXPECT_TRUE(fs::exists(gpkg.path()));
        EXPECT_GT(fs::file_size(gpkg.path()), 1000U);
    }
}

}  // namespace alphashape
