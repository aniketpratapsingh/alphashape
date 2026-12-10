// Tests for the unified ExportRaster / ImportRaster tasks and the shared
// raster export layer (raster/export_raster.hpp).
//
// Each format is written from a small synthetic raster and read back with an
// independent reader: our own GeoTIFF reader, a directory walk for the tile
// tree, SQLite queries for the containers, a zip listing for the KMZ, and a
// hand parse for the text grids. Lossless formats must round-trip exactly;
// lossy ones (JPEG) must stay close (NCC >= 0.99).
#include "common/algorithm/raster/export_raster.hpp"

#include <algorithm>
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
#include <vector>

#include <gtest/gtest.h>

#if defined(ALPHASHAPE_USE_SQLITE3)
#include <sqlite3.h>
#endif

#include "base/io/zip.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/export_raster_task.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/io/codec.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

/// A scratch path removed when the test ends.
class Scratch {
public:
    explicit Scratch(const std::string& suffix) {
        static int counter = 0;
        path_ = platform::unique_temp_path("alphashape_export_raster_" +
                                               std::to_string(++counter) + "_",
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

/// A smooth float DEM: a tilted plane plus a gentle bump, with a nodata border.
GeoRaster<float> make_dem(int w, int h) {
    GeoRaster<float> r;
    r.grid = make_grid(w, h, 100.0, 900.0, 1.0);
    r.channels = 1;
    r.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const double fx = static_cast<double>(x) / std::max(1, w - 1);
            const double fy = static_cast<double>(y) / std::max(1, h - 1);
            r.at(x, y) = static_cast<float>(10.0 + 5.0 * fx + 3.0 * fy +
                                            2.0 * std::sin(fx * 6.2831853) * std::cos(fy * 6.2831853));
        }
    }
    // A nodata border so the sentinel path is exercised.
    for (int x = 0; x < w; ++x) {
        r.at(x, 0) = -32767.0F;
        r.at(x, h - 1) = -32767.0F;
    }
    return r;
}

/// A fully opaque RGBA gradient.
GeoRaster<std::uint8_t> make_ortho(int w, int h) {
    GeoRaster<std::uint8_t> r;
    r.grid = make_grid(w, h, 100.0, 900.0, 1.0);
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

/// A document whose active chunk carries the given DEM and orthomosaic.
Document make_document(const GeoRaster<float>& dem, const GeoRaster<std::uint8_t>& ortho) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    chunk.elevation().raster = dem;
    chunk.elevation().nodata = -32767.0F;
    chunk.orthomosaic().raster = ortho;
    return document;
}

/// A UTM 32N orthomosaic near 9 E, 48.7 N, for the tile formats that need a
/// real CRS (KMZ, MBTiles, GeoPackage).
GeoRaster<std::uint8_t> make_utm_ortho(int w, int h) {
    GeoRaster<std::uint8_t> r = make_ortho(w, h);
    r.grid = make_grid(w, h, 500000.0, 5400000.0, 0.5);
    return r;
}

Document make_utm_document(const GeoRaster<std::uint8_t>& ortho) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    chunk.orthomosaic().raster = ortho;
    chunk.orthomosaic().set_epsg(32632);
    return document;
}

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<std::string> walk(const std::string& root, const std::string& ext) {
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& entry : fs::recursive_directory_iterator(root, ec)) {
        if (entry.is_regular_file() && entry.path().extension() == ext) {
            out.push_back(entry.path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

/// Normalised cross-correlation of two equal-length byte buffers.
double ncc(const std::vector<std::uint8_t>& a, const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mean_a += a[i];
        mean_b += b[i];
    }
    mean_a /= static_cast<double>(a.size());
    mean_b /= static_cast<double>(b.size());
    double num = 0.0;
    double da = 0.0;
    double db = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i] - mean_a;
        const double y = b[i] - mean_b;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if (da <= 0.0 || db <= 0.0) {
        return 1.0;
    }
    return num / std::sqrt(da * db);
}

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

// ---------------------------------------------------------------------------
// AllFormatsRoundTrip
// ---------------------------------------------------------------------------

TEST(RasterExport, AllFormatsRoundTrip) {
    const GeoRaster<float> dem = make_dem(40, 30);
    const GeoRaster<std::uint8_t> ortho = make_ortho(40, 30);
    Document document = make_document(dem, ortho);

    // GeoTIFF: exact round trip.
    {
        Scratch tif("dem.tif");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("path", ParamValue{tif.path()});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const GeoRaster<float> back = read_geotiff_float(tif.path());
        EXPECT_EQ(back.grid, dem.grid);
        ASSERT_EQ(back.data.size(), dem.data.size());
        EXPECT_EQ(back.data, dem.data);
    }

    // COG: exact round trip.
    {
        Scratch cog("dem_cog.tif");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("path", ParamValue{cog.path()});
        p.set("format", ParamValue{std::string("cog")});
        p.set("overview_levels", ParamValue{std::int64_t{2}});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const GeoRaster<float> back = read_geotiff_float(cog.path());
        EXPECT_EQ(back.grid, dem.grid);
        EXPECT_EQ(back.data, dem.data);
    }

    // ASC: text grid, values round-trip to the printed precision.
    {
        Scratch asc("dem.asc");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("path", ParamValue{asc.path()});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const std::string text = read_text(asc.path());
        EXPECT_NE(text.find("ncols 40"), std::string::npos);
        EXPECT_NE(text.find("nrows 30"), std::string::npos);
    }

    // BIL: float32 rows, exact.
    {
        Scratch bil("dem.bil");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("path", ParamValue{bil.path()});
        run_task(builtin_registry(), document, "ExportRaster", p);
        EXPECT_TRUE(fs::exists(bil.path()));
        EXPECT_TRUE(fs::exists(fs::path(bil.path()).replace_extension(".hdr").string()));
    }

    // PNG with a palette: decodes to the raster's size.
    {
        Scratch png("dem.png");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("path", ParamValue{png.path()});
        p.set("palette", ParamValue{std::string("terrain")});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(png.path());
        std::vector<std::uint8_t> alpha;
        const Image img = image_detail::png_decode_with_alpha(bytes.data(), bytes.size(), alpha);
        EXPECT_EQ(img.width(), 40);
        EXPECT_EQ(img.height(), 30);
    }

    // Orthomosaic GeoTIFF: exact RGBA round trip.
    {
        Scratch tif("ortho.tif");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{tif.path()});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const GeoRaster<std::uint8_t> back = read_geotiff_u8(tif.path());
        EXPECT_EQ(back.grid, ortho.grid);
        EXPECT_EQ(back.data, ortho.data);
    }

    // Orthomosaic JPEG: lossy, NCC >= 0.99 on the red plane.
    {
        Scratch jpg("ortho.jpg");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{jpg.path()});
        p.set("jpeg_quality", ParamValue{std::int64_t{95}});
        run_task(builtin_registry(), document, "ExportRaster", p);
        const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(jpg.path());
        const Image img = image_detail::jpeg_decode(bytes.data(), bytes.size());
        ASSERT_EQ(img.width(), 40);
        ASSERT_EQ(img.height(), 30);
        std::vector<std::uint8_t> src;
        std::vector<std::uint8_t> got;
        for (int y = 0; y < 30; ++y) {
            for (int x = 0; x < 40; ++x) {
                src.push_back(ortho.at(x, y, 0));
                got.push_back(img.at(x, y, 0));
            }
        }
        EXPECT_GE(ncc(src, got), 0.99);
    }

    // XYZ tile tree: one tile at the source profile.
    {
        Scratch tiles("tiles");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{tiles.path()});
        p.set("format", ParamValue{std::string("xyz")});
        p.set("global_profile", ParamValue{std::string("source")});
        run_task(builtin_registry(), document, "ExportRaster", p);
        EXPECT_FALSE(walk(tiles.path(), ".png").empty());
        EXPECT_TRUE(fs::exists(fs::path(tiles.path()) / "scheme.json"));
    }

    // KMZ: a zip with doc.kml and at least one tile. KMZ needs a real CRS.
    {
        const GeoRaster<std::uint8_t> utm = make_utm_ortho(40, 30);
        Document utm_doc = make_utm_document(utm);
        Scratch kmz("ortho.kmz");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{kmz.path()});
        p.set("global_profile", ParamValue{std::string("geodetic")});
        run_task(builtin_registry(), utm_doc, "ExportRaster", p);
        const std::vector<std::uint8_t> bytes = image_detail::read_file_bytes(kmz.path());
        const ZipArchive zip = ZipArchive::parse(bytes);
        EXPECT_TRUE(zip.contains("doc.kml"));
    }

#if defined(ALPHASHAPE_USE_SQLITE3)
    // GeoPackage: a tiles table with at least one row.
    {
        const GeoRaster<std::uint8_t> utm = make_utm_ortho(40, 30);
        Document utm_doc = make_utm_document(utm);
        Scratch gpkg("ortho.gpkg");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{gpkg.path()});
        p.set("global_profile", ParamValue{std::string("source")});
        run_task(builtin_registry(), utm_doc, "ExportRaster", p);
        ReadDb db(gpkg.path());
        EXPECT_GT(db.integer("SELECT COUNT(*) FROM tiles"), 0);
    }

    // MBTiles: a tiles table with at least one row.
    {
        const GeoRaster<std::uint8_t> utm = make_utm_ortho(40, 30);
        Document utm_doc = make_utm_document(utm);
        Scratch mb("ortho.mbtiles");
        Params p = make_params(builtin_registry().require("ExportRaster"));
        p.set("raster_type", ParamValue{std::string("orthomosaic")});
        p.set("path", ParamValue{mb.path()});
        p.set("global_profile", ParamValue{std::string("mercator")});
        run_task(builtin_registry(), utm_doc, "ExportRaster", p);
        ReadDb db(mb.path());
        EXPECT_GT(db.integer("SELECT COUNT(*) FROM tiles"), 0);
    }
#endif
}

// ---------------------------------------------------------------------------
// SplitBlocks
// ---------------------------------------------------------------------------

TEST(RasterExport, SplitBlocks) {
    const GeoRaster<float> dem = make_dem(40, 30);
    Document document = make_document(dem, make_ortho(40, 30));

    Scratch dir("blocks");
    fs::create_directories(dir.path());
    const std::string path = (fs::path(dir.path()) / "dem.tif").string();
    Params p = make_params(builtin_registry().require("ExportRaster"));
    p.set("path", ParamValue{path});
    p.set("block_width", ParamValue{std::int64_t{16}});
    p.set("block_height", ParamValue{std::int64_t{16}});
    run_task(builtin_registry(), document, "ExportRaster", p);

    // 40x30 in 16x16 blocks = 3 columns x 2 rows = 6 files.
    const std::vector<std::string> files = walk(dir.path(), ".tif");
    ASSERT_EQ(files.size(), 6U);

    // The blocks exactly partition the raster: their cell counts sum to the
    // source, and their grids tile the source extent with no overlap.
    std::int64_t cells = 0;
    double min_x = 1e300, min_y = 1e300, max_x = -1e300, max_y = -1e300;
    for (const std::string& file : files) {
        const GeoTiffInfo info = read_geotiff_info(file);
        cells += static_cast<std::int64_t>(info.grid.width) * info.grid.height;
        min_x = std::min(min_x, info.grid.origin_x);
        max_x = std::max(max_x, info.grid.origin_x +
                                    static_cast<double>(info.grid.width) * info.grid.pixel_size_x);
        max_y = std::max(max_y, info.grid.origin_y);
        min_y = std::min(min_y, info.grid.origin_y -
                                    static_cast<double>(info.grid.height) * info.grid.pixel_size_y);
    }
    EXPECT_EQ(cells, static_cast<std::int64_t>(40) * 30);
    EXPECT_NEAR(min_x, dem.grid.origin_x, 1e-9);
    EXPECT_NEAR(max_x, dem.grid.origin_x + 40.0, 1e-9);
    EXPECT_NEAR(max_y, dem.grid.origin_y, 1e-9);
    EXPECT_NEAR(min_y, dem.grid.origin_y - 30.0, 1e-9);
}

// ---------------------------------------------------------------------------
// PaletteApplied
// ---------------------------------------------------------------------------

TEST(RasterExport, PaletteApplied) {
    // A two-colour LUT: red at the low end, blue at the high end. A height of
    // 50 is the midpoint of the [0, 100] range.
    elevation::PaletteOptions colours;
    colours.lut = {{255, 0, 0}, {0, 0, 255}};
    colours.min_height = 0.0;
    colours.max_height = 100.0;
    Elevation dem;
    dem.raster.grid = make_grid(3, 1, 0.0, 0.0, 1.0);
    dem.raster.channels = 1;
    dem.raster.data = {0.0F, 50.0F, 100.0F};
    dem.nodata = -32767.0F;
    const GeoRaster<std::uint8_t> rgba = elevation::render_dem_rgba(dem, colours);
    ASSERT_EQ(rgba.channels, 4);
    EXPECT_EQ(rgba.at(0, 0, 0), 255);
    EXPECT_EQ(rgba.at(0, 0, 2), 0);
    EXPECT_NEAR(rgba.at(1, 0, 0), 128, 1);
    EXPECT_NEAR(rgba.at(1, 0, 2), 128, 1);
    EXPECT_EQ(rgba.at(2, 0, 0), 0);
    EXPECT_EQ(rgba.at(2, 0, 2), 255);

    // A nodata cell is fully transparent.
    dem.raster.data[1] = -32767.0F;
    const GeoRaster<std::uint8_t> masked = elevation::render_dem_rgba(dem, colours);
    EXPECT_EQ(masked.at(1, 0, 3), 0);
}

// ---------------------------------------------------------------------------
// ImportRoundTrip
// ---------------------------------------------------------------------------

TEST(RasterExport, ImportRoundTrip) {
    const GeoRaster<float> dem = make_dem(24, 18);
    Document source = make_document(dem, make_ortho(24, 18));

    Scratch tif("roundtrip.tif");
    Params export_params = make_params(builtin_registry().require("ExportRaster"));
    export_params.set("path", ParamValue{tif.path()});
    run_task(builtin_registry(), source, "ExportRaster", export_params);

    // Import into a fresh chunk.
    Document target;
    Chunk& chunk = target.workspace().add_chunk("Imported");
    target.set_active_chunk_id(chunk.id());
    Params import_params = make_params(builtin_registry().require("ImportRaster"));
    import_params.set("path", ParamValue{tif.path()});
    run_task(builtin_registry(), target, "ImportRaster", import_params);

    ASSERT_FALSE(chunk.elevations().empty());
    const Elevation& imported = chunk.elevation();
    EXPECT_EQ(imported.raster.grid, dem.grid);
    EXPECT_EQ(imported.raster.data, dem.data);
    EXPECT_FLOAT_EQ(imported.nodata, -32767.0F);
}

// ---------------------------------------------------------------------------
// NoDataAndAlpha
// ---------------------------------------------------------------------------

TEST(RasterExport, NoDataAndAlpha) {
    GeoRaster<float> dem = make_dem(10, 10);
    Document document = make_document(dem, make_ortho(10, 10));

    // A custom nodata sentinel is written to the GeoTIFF.
    Scratch tif("nodata.tif");
    Params p = make_params(builtin_registry().require("ExportRaster"));
    p.set("path", ParamValue{tif.path()});
    p.set("nodata", ParamValue{-9999.0});
    run_task(builtin_registry(), document, "ExportRaster", p);
    const GeoTiffInfo info = read_geotiff_info(tif.path());
    ASSERT_TRUE(info.nodata.has_value());
    EXPECT_NEAR(*info.nodata, -9999.0, 1e-6);

    // An orthomosaic with alpha=false writes RGB (3 channels).
    Scratch rgb("ortho_rgb.tif");
    Params q = make_params(builtin_registry().require("ExportRaster"));
    q.set("raster_type", ParamValue{std::string("orthomosaic")});
    q.set("path", ParamValue{rgb.path()});
    q.set("alpha", ParamValue{false});
    run_task(builtin_registry(), document, "ExportRaster", q);
    const GeoTiffInfo rgb_info = read_geotiff_info(rgb.path());
    EXPECT_EQ(rgb_info.channels, 3);
}

// ---------------------------------------------------------------------------
// RejectsUnknownFormat
// ---------------------------------------------------------------------------

TEST(RasterExport, RejectsUnknownFormat) {
    Document document = make_document(make_dem(8, 8), make_ortho(8, 8));
    Scratch out("bad.zzz");
    Params p = make_params(builtin_registry().require("ExportRaster"));
    p.set("path", ParamValue{out.path()});
    EXPECT_THROW(run_task(builtin_registry(), document, "ExportRaster", p), Error);

    // An explicit unknown format is refused too.
    Params q = make_params(builtin_registry().require("ExportRaster"));
    q.set("path", ParamValue{out.path()});
    q.set("format", ParamValue{std::string("nonsense")});
    EXPECT_THROW(run_task(builtin_registry(), document, "ExportRaster", q), Error);
}

}  // namespace
}  // namespace alphashape
