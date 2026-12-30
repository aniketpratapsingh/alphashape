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
#include <memory>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "base/utils/rss_sampler.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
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

Orthomosaic memory_ortho(int w, int h) {
    Orthomosaic ortho;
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

Orthomosaic store_ortho(int w, int h, std::shared_ptr<ScratchDir> scratch, int tile_size = 128) {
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
