// ExportOrthomosaic of a store-backed orthomosaic streams window by window and
// writes the same bytes as the whole-raster writer does for the same pixels.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(ALPHASHAPE_USE_SQLITE3)
#include <sqlite3.h>
#endif

#include "base/io/scratch_dir.hpp"
#include "base/io/zip.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/algorithm/elevation/export_crs.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "image/io/codec.hpp"
#include "model/raster/geo_raster.hpp"
#include "model/raster/geotiff.hpp"
#include "model/raster/tiled_raster_store.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

RasterGrid make_grid(int w, int h) {
    RasterGrid grid;
    grid.width = w;
    grid.height = h;
    grid.origin_x = 500000.0;
    grid.origin_y = 5300000.0;
    grid.pixel_size_x = 0.25;
    grid.pixel_size_y = 0.25;
    return grid;
}

/// Smooth colour with holes: some cells are transparent but keep a non-zero
/// colour, so the alpha-weighted overview reduction and the RGB export (which
/// drops alpha) both see differences.
void pattern(int x, int y, std::uint8_t* px) {
    px[0] = static_cast<std::uint8_t>(((x >> 1) + (y >> 2)) & 0xFF);
    px[1] = static_cast<std::uint8_t>((x * 3 + y * 5) & 0xFF);
    px[2] = static_cast<std::uint8_t>(((x ^ y) >> 1) & 0xFF);
    const bool hole = (x / 37 + y / 41) % 5 == 0;
    px[3] = hole ? std::uint8_t{0} : static_cast<std::uint8_t>(x % 7 == 0 ? 128 : 255);
}

Orthomosaic memory_ortho(int w, int h, int epsg = 0) {
    Orthomosaic ortho;
    ortho.set_epsg(epsg);
    ortho.raster.grid = make_grid(w, h);
    ortho.raster.channels = 4;
    ortho.raster.data.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            pattern(x, y,
                    ortho.raster.data.data() +
                        (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                         static_cast<std::size_t>(x)) * 4U);
        }
    }
    return ortho;
}

Orthomosaic store_ortho(int w, int h, std::shared_ptr<ScratchDir> scratch, int tile_size = 128,
                        int epsg = 0) {
    TiledRasterOptions<std::uint8_t> options;
    options.tile_size = tile_size;
    options.channels = 4;
    options.grid = make_grid(w, h);
    options.root = scratch->file("ortho");
    options.compression = 1;
    options.memory_cache_bytes = 16ULL * 1024ULL * 1024ULL;
    options.source = "test orthomosaic";
    auto store = std::make_shared<TiledRasterStore<std::uint8_t>>(
        TiledRasterStore<std::uint8_t>::create(options));
    const int kBand = tile_size;
    std::vector<std::uint8_t> band(static_cast<std::size_t>(w) * static_cast<std::size_t>(kBand) * 4U);
    for (int y0 = 0; y0 < h; y0 += kBand) {
        const int rows = std::min(kBand, h - y0);
        for (int r = 0; r < rows; ++r) {
            for (int x = 0; x < w; ++x) {
                pattern(x, y0 + r,
                        band.data() + (static_cast<std::size_t>(r) * static_cast<std::size_t>(w) +
                                       static_cast<std::size_t>(x)) * 4U);
            }
        }
        store->write_window(0, y0, w, rows, band.data());
    }
    Orthomosaic ortho;
    ortho.set_epsg(epsg);
    ortho.raster.grid = make_grid(w, h);
    ortho.raster.channels = 4;
    ortho.store = store;
    ortho.store_scratch = std::move(scratch);
    return ortho;
}

std::unique_ptr<Document> document_with(const Orthomosaic& ortho) {
    auto document = std::make_unique<Document>();
    Chunk& chunk = document->workspace().add_chunk("export");
    document->set_active_chunk_id(chunk.id());
    chunk.orthomosaic() = ortho;
    return document;
}

std::vector<char> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

struct Option {
    const char* name;
    std::vector<std::pair<const char*, ParamValue>> values;
};

void apply(Params& params, const Option& option, const std::string& path) {
    params.set("path", ParamValue{path});
    for (const auto& [key, value] : option.values) {
        params.set(key, value);
    }
}

std::vector<Option> option_matrix() {
    const auto i = [](std::int64_t v) { return ParamValue{v}; };
    const auto b = [](bool v) { return ParamValue{v}; };
    const auto s = [](const char* v) { return ParamValue{std::string{v}}; };
    return {
        {"default", {}},
        {"strips", {{"tiled", b(false)}}},
        {"tile64", {{"tile_size", i(64)}}},
        {"tile48_lzw", {{"tile_size", i(48)}, {"compression", s("lzw")}}},
        {"none", {{"compression", s("none")}}},
        {"packbits", {{"compression", s("packbits")}}},
        {"jpeg_rgb", {{"compression", s("jpeg")}, {"alpha", b(false)}, {"jpeg_quality", i(75)}}},
        {"rgb", {{"alpha", b(false)}}},
        {"bigtiff", {{"bigtiff", b(true)}}},
        {"world_file", {{"world_file", b(true)}}},
        {"strip_height", {{"strip_height", i(32)}}},
        {"cog", {{"cog", b(true)}}},
        {"cog_lzw_rgb", {{"cog", b(true)}, {"compression", s("lzw")}, {"alpha", b(false)}}},
        {"overviews2", {{"overview_levels", i(2)}}},
        {"overviews_auto", {{"overview_levels", i(-1)}, {"tile_size", i(64)}}},
        {"overviews_jpeg", {{"overview_levels", i(2)}, {"compression", s("jpeg")},
                            {"alpha", b(false)}}},
        {"overviews_strips", {{"overview_levels", i(2)}, {"strip_height", i(64)}}},
        {"overviews_none_codec", {{"overview_levels", i(3)}, {"compression", s("none")}}},
    };
}

void expect_stream_equals_whole(int w, int h) {
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "export-stream-identity");
    const Orthomosaic store = store_ortho(w, h, scratch);
    const Orthomosaic memory = memory_ortho(w, h);
    ASSERT_TRUE(store.store_backed());
    ASSERT_FALSE(memory.store_backed());
    auto store_doc = document_with(store);
    auto memory_doc = document_with(memory);

    const fs::path dir = fs::path(platform::unique_temp_path("alphashape_export_stream_", ""));
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (const Option& option : option_matrix()) {
        SCOPED_TRACE(std::string(option.name) + " " + std::to_string(w) + "x" + std::to_string(h));
        const std::string streamed = (dir / (std::string(option.name) + "_stream.tif")).string();
        const std::string whole = (dir / (std::string(option.name) + "_whole.tif")).string();

        Orthomosaic::reset_materialise_count();
        Params streamed_params = make_params(builtin_registry().require("ExportOrthomosaic"));
        apply(streamed_params, option, streamed);
        run_task(builtin_registry(), *store_doc, "ExportOrthomosaic", streamed_params);
        EXPECT_EQ(Orthomosaic::materialise_count(), 0U) << "the export materialised the store";

        Params whole_params = make_params(builtin_registry().require("ExportOrthomosaic"));
        apply(whole_params, option, whole);
        run_task(builtin_registry(), *memory_doc, "ExportOrthomosaic", whole_params);

        const std::vector<char> a = read_bytes(streamed);
        const std::vector<char> b = read_bytes(whole);
        ASSERT_FALSE(a.empty());
        EXPECT_EQ(a.size(), b.size());
        EXPECT_TRUE(a == b) << "streamed and whole-raster files differ";
        const fs::path tfw_a = fs::path(streamed).replace_extension(".tfw");
        const fs::path tfw_b = fs::path(whole).replace_extension(".tfw");
        EXPECT_EQ(fs::exists(tfw_a), fs::exists(tfw_b));
        if (fs::exists(tfw_a) && fs::exists(tfw_b)) {
            EXPECT_EQ(read_bytes(tfw_a.string()).size(), read_bytes(tfw_b.string()).size());
        }
        // No scratch files are left next to the output.
        std::size_t leftovers = 0;
        for (const auto& entry : fs::directory_iterator(dir)) {
            const std::string name = entry.path().filename().string();
            leftovers += (name.find(".cogpart") != std::string::npos ||
                          name.find(".cogspill") != std::string::npos)
                             ? 1U
                             : 0U;
        }
        EXPECT_EQ(leftovers, 0U);
    }
    fs::remove_all(dir, ec);
}

}  // namespace

TEST(OrthoExportStream, StreamedFilesEqualTheWholeRasterWriter) {
    expect_stream_equals_whole(701, 533);
}

TEST(OrthoExportStream, StreamedFilesEqualOnAGridThatFitsOneTile) {
    expect_stream_equals_whole(100, 37);
}

TEST(OrthoExportStream, LargeStoreExportStaysBounded) {
    // A 8000x8000 store (256 MiB of RGBA) is exported with the Cloud-Optimized
    // layout and overviews, the layout that needs the most per level. The export
    // never materialises the grid and the resident set grows by well under the
    // size of one copy of it.
    constexpr int kSide = 8000;
    constexpr double kBoundMb = 128.0;
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "export-stream-large");
    const Orthomosaic ortho = store_ortho(kSide, kSide, scratch, 512);
    ASSERT_TRUE(ortho.store_backed());
    auto document = document_with(ortho);

    const fs::path dir = fs::path(platform::unique_temp_path("alphashape_export_stream_big_", ""));
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string path = (dir / "large.tif").string();

    Params params = make_params(builtin_registry().require("ExportOrthomosaic"));
    params.set("path", ParamValue{path});
    params.set("overview_levels", ParamValue{std::int64_t{-1}});
    params.set("compression", ParamValue{std::string{"lzw"}});
    Orthomosaic::reset_materialise_count();
    const std::uint64_t baseline = platform::current_resident_set_bytes();
    std::uint64_t peak = 0;
    {
        base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
        run_task(builtin_registry(), *document, "ExportOrthomosaic", params);
        peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
        sampler.stop();
    }
    const double growth_mb =
        (static_cast<double>(peak) - static_cast<double>(baseline)) / (1024.0 * 1024.0);
    std::cout << "[ortho-export-stream] " << kSide << "x" << kSide << " cells (256 MiB), "
              << "RSS growth " << growth_mb << " MB (bound " << kBoundMb << " MB)\n";
    EXPECT_EQ(Orthomosaic::materialise_count(), 0U);
    EXPECT_FALSE(ortho.materialised_cache);
    ASSERT_TRUE(fs::exists(path));
    EXPECT_GT(fs::file_size(path), 0U);
#if defined(ALPHASHAPE_SANITIZED_BUILD)
    (void)growth_mb;
#else
    EXPECT_LE(growth_mb, kBoundMb) << "the export grew the resident set by " << growth_mb << " MB";
#endif
    fs::remove_all(dir, ec);
}

#if defined(ALPHASHAPE_USE_PROJ)

namespace {

// ---------------------------------------------------------------------------
// Reprojected exports and the tile formats stream too.
// ---------------------------------------------------------------------------

constexpr int kUtm32 = 32632;

/// One export target: the ortho's own CRS at a new cell, another UTM zone (the
/// grid is rotated against the source's, so a band reads a skewed source window),
/// Web Mercator by its legacy code, and geographic coordinates.
struct ExportTarget {
    const char* name;
    std::int64_t projection;
    const char* crs;
    double resolution;
};

std::vector<ExportTarget> target_matrix() {
    return {
        {"same_crs_same_cell", 0, "EPSG:32632", 0.0},
        {"same_crs_new_cell", 0, "EPSG:32632", 0.4},
        {"web_mercator", 0, "EPSG:32633", 0.0},
        {"web_mercator_cell", 0, "EPSG:32633", 0.3},
        {"mercator_code", 3857, "", 0.0},
        {"geographic", 0, "EPSG:4326", 0.0},
    };
}

void apply_target(Params& params, const ExportTarget& target) {
    if (target.projection != 0) {
        params.set("projection", ParamValue{target.projection});
    }
    if (std::string(target.crs) != "") {
        params.set("crs", ParamValue{std::string{target.crs}});
    }
    if (target.resolution > 0.0) {
        params.set("resolution", ParamValue{target.resolution});
    }
}

fs::path make_temp_dir(const char* prefix) {
    const fs::path dir = fs::path(platform::unique_temp_path(prefix, ""));
    std::error_code ec;
    fs::create_directories(dir, ec);
    return dir;
}

/// Every file under `root` (relative path -> bytes).
std::map<std::string, std::vector<char>> read_tree(const fs::path& root) {
    std::map<std::string, std::vector<char>> files;
    for (const auto& entry : fs::recursive_directory_iterator(root)) {
        if (entry.is_regular_file()) {
            files[fs::relative(entry.path(), root).generic_string()] =
                read_bytes(entry.path().string());
        }
    }
    return files;
}

#if defined(ALPHASHAPE_USE_SQLITE3)
/// Rows of a query as text, blobs hex-free: the raw bytes under a "b:" prefix.
std::vector<std::string> query_rows(const std::string& path, const std::string& sql) {
    sqlite3* db = nullptr;
    EXPECT_EQ(sqlite3_open_v2(path.c_str(), &db, SQLITE_OPEN_READONLY, nullptr), SQLITE_OK);
    std::vector<std::string> rows;
    sqlite3_stmt* stmt = nullptr;
    if (db != nullptr && sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) == SQLITE_OK) {
        while (sqlite3_step(stmt) == SQLITE_ROW) {
            std::string row;
            for (int c = 0; c < sqlite3_column_count(stmt); ++c) {
                if (sqlite3_column_type(stmt, c) == SQLITE_BLOB) {
                    const auto* p = static_cast<const char*>(sqlite3_column_blob(stmt, c));
                    row += "b:" + std::string(p, p + sqlite3_column_bytes(stmt, c));
                } else {
                    const auto* t = sqlite3_column_text(stmt, c);
                    row += t == nullptr ? "NULL" : reinterpret_cast<const char*>(t);
                }
                row += '|';
            }
            rows.push_back(std::move(row));
        }
    } else {
        ADD_FAILURE() << "cannot run " << sql;
    }
    sqlite3_finalize(stmt);
    sqlite3_close(db);
    return rows;
}
#endif

struct TileCase {
    const char* name;
    const char* format;  // tiles, gpkg, mbtiles, kmz
    std::vector<std::pair<const char*, ParamValue>> values;
};

std::vector<TileCase> tile_cases() {
    const auto i = [](std::int64_t v) { return ParamValue{v}; };
    const auto s = [](const char* v) { return ParamValue{std::string{v}}; };
    const auto b = [](bool v) { return ParamValue{v}; };
    return {
        {"tiles_mercator", "tiles", {{"global_profile", s("mercator")}, {"tile_levels", i(3)}}},
        {"tiles_source", "tiles", {{"global_profile", s("source")}, {"tile_size", i(64)},
                                   {"tile_levels", i(4)}}},
        {"tiles_geodetic_jpeg", "tiles", {{"global_profile", s("geodetic")},
                                          {"tile_format", s("jpeg")}, {"jpeg_quality", i(70)},
                                          {"tile_levels", i(3)}}},
        {"tiles_tms_no_meta", "tiles", {{"global_profile", s("source")}, {"tile_size", i(48)},
                                        {"tile_scheme", s("tms")}, {"tile_metadata", b(false)},
                                        {"tile_levels", i(3)}}},
        {"tiles_max_zoom", "tiles", {{"global_profile", s("source")}, {"tile_size", i(32)},
                                     {"max_zoom", i(3)}, {"tile_levels", i(2)}}},
        {"gpkg_source", "gpkg", {{"global_profile", s("source")}, {"tile_size", i(64)},
                                 {"tile_levels", i(3)}}},
        {"gpkg_mercator", "gpkg", {{"global_profile", s("mercator")}, {"tile_levels", i(2)}}},
        {"mbtiles_mercator", "mbtiles", {{"global_profile", s("mercator")},
                                         {"tile_levels", i(3)}, {"layer_name", s("ortho")}}},
        {"mbtiles_jpeg", "mbtiles", {{"global_profile", s("mercator")},
                                     {"tile_format", s("jpeg")}, {"tile_levels", i(2)}}},
        {"kmz_geodetic", "kmz", {{"tile_levels", i(3)}}},
        {"kmz_mercator_depth", "kmz", {{"global_profile", s("mercator")}, {"tile_levels", i(3)},
                                       {"folder_depth", i(2)}}},
    };
}

void expect_same_output(const std::string& format, const std::string& a, const std::string& b) {
    if (format == "tiles") {
        // A directory of tiles has no non-deterministic bytes: every file is equal.
        const auto left = read_tree(a);
        const auto right = read_tree(b);
        ASSERT_FALSE(left.empty());
        ASSERT_EQ(left.size(), right.size());
        for (const auto& [name, bytes] : left) {
            const auto it = right.find(name);
            ASSERT_TRUE(it != right.end()) << name;
            EXPECT_TRUE(bytes == it->second) << name << " differs";
        }
    } else if (format == "kmz") {
        // Zip entries carry a modification time, so the archives are compared by
        // entry name and decoded content.
        const ZipArchive left = ZipArchive::parse(image_detail::read_file_bytes(a));
        const ZipArchive right = ZipArchive::parse(image_detail::read_file_bytes(b));
        ASSERT_EQ(left.entries().size(), right.entries().size());
        for (const ZipEntry& entry : left.entries()) {
            ASSERT_TRUE(right.contains(entry.name)) << entry.name;
            EXPECT_TRUE(entry.data == right.read(entry.name)) << entry.name << " differs";
        }
        ASSERT_TRUE(left.contains("doc.kml"));
    } else {
#if defined(ALPHASHAPE_USE_SQLITE3)
        // SQLite files carry creation timestamps (the GeoPackage's last_change
        // default) and page layout, so the decoded tiles and metadata are compared.
        const std::string tiles =
            "SELECT zoom_level, tile_column, tile_row, tile_data FROM tiles "
            "ORDER BY zoom_level, tile_column, tile_row";
        const auto left = query_rows(a, tiles);
        EXPECT_FALSE(left.empty());
        EXPECT_TRUE(left == query_rows(b, tiles));
        if (format == "mbtiles") {
            const std::string meta = "SELECT name, value FROM metadata ORDER BY name";
            EXPECT_TRUE(query_rows(a, meta) == query_rows(b, meta));
        } else {
            for (const char* sql :
                 {"SELECT table_name, zoom_level, matrix_width, matrix_height, tile_width, "
                  "tile_height, pixel_x_size, pixel_y_size FROM gpkg_tile_matrix ORDER BY "
                  "zoom_level",
                  "SELECT table_name, srs_id, min_x, min_y, max_x, max_y FROM "
                  "gpkg_tile_matrix_set",
                  "SELECT table_name, data_type, identifier, min_x, min_y, max_x, max_y, srs_id "
                  "FROM gpkg_contents",
                  "SELECT srs_name, srs_id, organization, definition FROM gpkg_spatial_ref_sys "
                  "ORDER BY srs_id"}) {
                EXPECT_TRUE(query_rows(a, sql) == query_rows(b, sql)) << sql;
            }
        }
#else
        GTEST_SKIP() << "built without SQLite";
#endif
    }
}

}  // namespace

TEST(OrthoExportStream, ReprojectedGeoTiffsEqualTheWholeRasterPath) {
    // 701x533 cells at 0.25 m: the reprojected grids span several 256-row bands.
    constexpr int kW = 701;
    constexpr int kH = 533;
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "export-stream-reproject");
    const Orthomosaic store = store_ortho(kW, kH, scratch, 128, kUtm32);
    const Orthomosaic memory = memory_ortho(kW, kH, kUtm32);
    auto store_doc = document_with(store);
    auto memory_doc = document_with(memory);
    const fs::path dir = make_temp_dir("alphashape_export_stream_rp_");

    const std::set<std::string> layouts = {"default",     "strips",      "rgb",
                                           "world_file",  "bigtiff",     "cog",
                                           "cog_lzw_rgb", "overviews2",  "overviews_auto",
                                           "overviews_strips", "tile48_lzw"};
    for (const ExportTarget& target : target_matrix()) {
        for (const Option& option : option_matrix()) {
            if (layouts.count(option.name) == 0) {
                continue;
            }
            SCOPED_TRACE(std::string(target.name) + " / " + option.name);
            const std::string streamed = (dir / "stream.tif").string();
            const std::string whole = (dir / "whole.tif").string();
            fs::remove(streamed);
            fs::remove(whole);

            Orthomosaic::reset_materialise_count();
            Params streamed_params = make_params(builtin_registry().require("ExportOrthomosaic"));
            apply(streamed_params, option, streamed);
            apply_target(streamed_params, target);
            run_task(builtin_registry(), *store_doc, "ExportOrthomosaic", streamed_params);
            EXPECT_EQ(Orthomosaic::materialise_count(), 0U) << "the export materialised the store";

            Params whole_params = make_params(builtin_registry().require("ExportOrthomosaic"));
            apply(whole_params, option, whole);
            apply_target(whole_params, target);
            run_task(builtin_registry(), *memory_doc, "ExportOrthomosaic", whole_params);

            const std::vector<char> a = read_bytes(streamed);
            const std::vector<char> b = read_bytes(whole);
            ASSERT_FALSE(a.empty());
            EXPECT_EQ(a.size(), b.size());
            EXPECT_TRUE(a == b) << "streamed and whole-raster files differ";
            const fs::path tfw_a = fs::path(streamed).replace_extension(".tfw");
            const fs::path tfw_b = fs::path(whole).replace_extension(".tfw");
            ASSERT_EQ(fs::exists(tfw_a), fs::exists(tfw_b));
            if (fs::exists(tfw_a)) {
                EXPECT_TRUE(read_bytes(tfw_a.string()) == read_bytes(tfw_b.string()));
                fs::remove(tfw_a);
                fs::remove(tfw_b);
            }
        }
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST(OrthoExportStream, TileFormatsEqualTheWholeRasterPath) {
    constexpr int kW = 401;
    constexpr int kH = 333;
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "export-stream-tiles");
    const Orthomosaic store = store_ortho(kW, kH, scratch, 128, kUtm32);
    const Orthomosaic memory = memory_ortho(kW, kH, kUtm32);
    auto store_doc = document_with(store);
    auto memory_doc = document_with(memory);
    const fs::path dir = make_temp_dir("alphashape_export_stream_tiles_");

    // The stored CRS, then a reprojection (another zone, rotated) in front of the
    // pyramid. The source profile cuts the target's own plane.
    const std::vector<ExportTarget> targets = {
        {"own", 0, "", 0.0},
        {"web_mercator", 0, "EPSG:32633", 0.0},
        {"recell", 0, "EPSG:32632", 0.5},
    };
    for (const ExportTarget& target : targets) {
        for (const TileCase& tile : tile_cases()) {
            SCOPED_TRACE(std::string(target.name) + " / " + tile.name);
            const bool is_tree = std::string(tile.format) == "tiles";
            const std::string suffix = is_tree ? "" : std::string(".") + tile.format;
            const std::string streamed = (dir / ("stream_" + std::string(tile.name) + suffix)).string();
            const std::string whole = (dir / ("whole_" + std::string(tile.name) + suffix)).string();
            for (const std::string& path : {streamed, whole}) {
                std::error_code ec;
                fs::remove_all(path, ec);
            }
            const auto run = [&](Document& doc, const std::string& path) {
                Params params = make_params(builtin_registry().require("ExportOrthomosaic"));
                params.set("path", ParamValue{path});
                params.set("format", ParamValue{std::string{tile.format}});
                for (const auto& [key, value] : tile.values) {
                    params.set(key, value);
                }
                apply_target(params, target);
                run_task(builtin_registry(), doc, "ExportOrthomosaic", params);
            };
            Orthomosaic::reset_materialise_count();
            run(*store_doc, streamed);
            EXPECT_EQ(Orthomosaic::materialise_count(), 0U) << "the export materialised the store";
            run(*memory_doc, whole);
            expect_same_output(tile.format, streamed, whole);
        }
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
}

TEST(OrthoExportStream, LargeReprojectedAndTiledExportsStayBounded) {
    // A tall, narrow store (1500 x 64000 cells, 366 MiB of RGBA) exported reprojected
    // as a Cloud-Optimized GeoTIFF with overviews, then as an XYZ tile tree on Web
    // Mercator and as a source-profile tree. The streaming working set grows with
    // the WIDTH of the grid (a band or a row of tiles), not its area, so a tall
    // raster makes the materialised size several times the bound: each bound is
    // checked against the bytes a materialising step would hold.
    constexpr int kWidth = 1500;
    constexpr int kHeight = 64000;
#ifndef _WIN32
    setenv("ALPHASHAPE_COG_RSS_TRACE", "1", 1);  // TEMPORARY
#endif
    constexpr double kMiB = 1024.0 * 1024.0;
    auto scratch = std::make_shared<ScratchDir>(fs::path{}, "export-stream-large-rp");
    const Orthomosaic ortho = store_ortho(kWidth, kHeight, scratch, 512, kUtm32);
    ASSERT_TRUE(ortho.store_backed());
    auto document = document_with(ortho);
    const fs::path dir = make_temp_dir("alphashape_export_stream_big_rp_");

    const double source_mb = static_cast<double>(kWidth) * kHeight * 4.0 / kMiB;
    const elevation::ExportCrs web_mercator = elevation::parse_export_crs(0, "EPSG:3857", 0.0, "test");
    const RasterGrid warped =
        elevation::plan_export_raster(ortho.raster.grid, ortho.crs, web_mercator, "test").grid;
    const double warped_mb = static_cast<double>(warped.width) * warped.height * 4.0 / kMiB;

    struct Run {
        const char* name;
        std::vector<std::pair<const char*, ParamValue>> values;
        std::string path;
        double bound_mb;      ///< 0: measured and printed only
        double material_mb;   ///< what a materialising step would hold
        double max_fraction;  ///< the bound must stay under this share of material_mb
    };
    const auto s = [](const char* v) { return ParamValue{std::string{v}}; };
    const auto i = [](std::int64_t v) { return ParamValue{v}; };
    // Measured RSS growth on CI at 1500 x 64000 (MB; max over macOS / Linux / Windows):
    // reprojected COG 128.7, unreprojected COG 78.5, Mercator tree 10.7, source tree
    // 7.3. The bounds are 1.5x those. The trees grow with the width only (about 1 MB
    // on Linux/macOS), so their bounds are under a third of what materialising would
    // hold. The Cloud-Optimized writer (unreprojected too) grows with the height, at
    // roughly a fifth of the raw size, so its bound can only be held under 0.6 of it.
    std::vector<Run> runs = {
        {"reprojected COG",
         {{"crs", s("EPSG:3857")}, {"overview_levels", i(-1)}, {"compression", s("lzw")}},
         (dir / "large.tif").string(), 195.0, warped_mb, 0.6},
        {"unreprojected COG",
         {{"overview_levels", i(-1)}, {"compression", s("lzw")}},
         (dir / "plain.tif").string(), 0.0, source_mb, 1.0},
        {"mercator tiles",
         {{"format", s("tiles")}, {"global_profile", s("mercator")}, {"tile_levels", i(2)},
          {"max_zoom", i(18)}},
         (dir / "mercator").string(), 16.0, warped_mb / 4.0, 1.0 / 3.0},
        {"source tiles",
         {{"format", s("tiles")}, {"global_profile", s("source")}, {"tile_levels", i(4)}},
         (dir / "source").string(), 16.0, source_mb, 1.0 / 3.0},
    };
    for (const Run& run : runs) {
        if (run.bound_mb > 0.0) {
            EXPECT_LT(run.bound_mb, run.material_mb * run.max_fraction)
                << run.name << ": the bound must stay well under the materialised size";
        }
        Params params = make_params(builtin_registry().require("ExportOrthomosaic"));
        params.set("path", ParamValue{run.path});
        for (const auto& [key, value] : run.values) {
            params.set(key, value);
        }
        Orthomosaic::reset_materialise_count();
        const std::uint64_t baseline = platform::current_resident_set_bytes();
        std::uint64_t peak = 0;
        {
            base::RssSampler sampler(std::chrono::milliseconds(10), 65536);
            run_task(builtin_registry(), *document, "ExportOrthomosaic", params);
            peak = std::max(sampler.peak(), platform::current_resident_set_bytes());
            sampler.stop();
        }
        const double growth_mb = (static_cast<double>(peak) - static_cast<double>(baseline)) / kMiB;
        std::cout << "[ortho-export-stream] " << run.name << ": " << kWidth << "x" << kHeight
                  << " cells, materialised would be " << run.material_mb << " MB, RSS growth "
                  << growth_mb << " MB (bound " << run.bound_mb << " MB)\n";
        EXPECT_EQ(Orthomosaic::materialise_count(), 0U) << run.name;
        EXPECT_FALSE(ortho.materialised_cache) << run.name;
        ASSERT_TRUE(fs::exists(run.path)) << run.name;
#if defined(ALPHASHAPE_SANITIZED_BUILD)
        (void)growth_mb;
#else
        if (run.bound_mb > 0.0) {
            EXPECT_LE(growth_mb, run.bound_mb)
                << run.name << " grew the resident set by " << growth_mb << " MB";
        }
#endif
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    ADD_FAILURE() << "TEMPORARY: forcing log output";
}

#endif  // ALPHASHAPE_USE_PROJ

TEST(OrthoExportStream, VerticalGeoKeysMatchOnTheCloudOptimizedPath) {
    // The writer-level streamed and whole-raster Cloud-Optimized writers lay the
    // file out from the same GeoKey encoding, vertical keys included.
    const Orthomosaic memory = memory_ortho(300, 211);
    GeoRaster<std::uint8_t> raster;
    raster.grid = memory.raster.grid;
    raster.channels = 4;
    raster.data = memory.raster.data;
    const fs::path dir = fs::path(platform::unique_temp_path("alphashape_export_stream_vk_", ""));
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (const int overviews : {0, 2}) {
        SCOPED_TRACE("overviews " + std::to_string(overviews));
        GeoTiffOptions options;
        options.epsg = 32632;
        options.vertical_epsg = 5773;
        options.vertical_units = 9001;
        options.vertical_citation = "test vertical datum";
        options.cog = true;
        options.overview_levels = overviews;
        const std::string whole = (dir / "whole.tif").string();
        const std::string streamed = (dir / "streamed.tif").string();
        write_geotiff(whole, raster, options);
        write_geotiff_u8_streaming(
            streamed, raster.grid, 4,
            [&raster](int x0, int y0, int w, int h, std::uint8_t* out) {
                for (int y = 0; y < h; ++y) {
                    const std::uint8_t* src =
                        raster.data.data() +
                        (static_cast<std::size_t>(y0 + y) * static_cast<std::size_t>(raster.grid.width) +
                         static_cast<std::size_t>(x0)) * 4U;
                    std::copy(src, src + static_cast<std::size_t>(w) * 4U,
                              out + static_cast<std::size_t>(y) * static_cast<std::size_t>(w) * 4U);
                }
            },
            options);
        EXPECT_TRUE(read_bytes(whole) == read_bytes(streamed));
    }
    fs::remove_all(dir, ec);
}

}  // namespace alphashape
