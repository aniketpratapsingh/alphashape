// test_vertical_heights.cpp -- which heights an output holds, and the opt-in
// conversion to orthometric heights.
//
// Heights the engine produces are ellipsoidal (above the WGS 84 ellipsoid). Every
// DEM GeoTIFF and LAS file now says so in its vertical keys, and an export can
// convert to a vertical datum through a geoid grid. What is pinned:
//   * the label for an ellipsoidal CRS, another datum, a compound CRS and the
//     local frame; a vertical datum on a chunk CRS does not relabel the heights;
//   * the label survives a DEM GeoTIFF and a LAS round trip, ellipsoidal and
//     compound, and writing it changes no pixel value, grid or horizontal CRS;
//   * the conversion subtracts the geoid undulation N cell by cell (against the
//     checked-in 1-degree EGM96 subset), for a geographic and a projected DEM;
//   * a grid that cannot be found is an error naming it, never N = 0.

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <gtest/gtest.h>

#include "base/platform/temp.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/height_label.hpp"
#include "common/algorithm/io/las_reader.hpp"
#include "common/algorithm/io/las_writer.hpp"
#include "common/core/assets.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"
#include "model/crs/coordinate_system.hpp"
#include "model/crs/geoid.hpp"
#include "model/crs/proj_context.hpp"
#include "model/crs/transform.hpp"
#include "model/crs/vertical.hpp"
#include "model/geo/geodesy.hpp"
#include "model/mesh/point_cloud.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

const fs::path kFixtureDir = fs::path(__FILE__).parent_path() / "fixtures" / "crs";

std::string subset_grid() { return (kFixtureDir / "egm96_subset.tif").string(); }

CRS epsg_crs(int code) {
    CRS crs;
    crs.epsg = code;
    return crs;
}

crs::VerticalCrs egm96() { return crs::vertical_crs_from_text("EGM96"); }

/// A w x h raster of `value` whose top-left corner is (x, y) with square cells.
GeoRaster<float> flat_raster(int w, int h, double x, double y, double cell, float value) {
    GeoRaster<float> raster;
    raster.grid.width = w;
    raster.grid.height = h;
    raster.grid.origin_x = x;
    raster.grid.origin_y = y;
    raster.grid.pixel_size_x = cell;
    raster.grid.pixel_size_y = cell;
    raster.channels = 1;
    raster.data.assign(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), value);
    return raster;
}

/// A raster whose values differ per cell, so a shifted or reordered write shows.
GeoRaster<float> ramp_raster(int w, int h, double x, double y, double cell) {
    GeoRaster<float> raster = flat_raster(w, h, x, y, cell, 0.0F);
    for (std::size_t i = 0; i < raster.data.size(); ++i) {
        raster.data[i] = 100.0F + 0.25F * static_cast<float>(i);
    }
    return raster;
}

std::string temp_tif(const char* stem) { return platform::unique_temp_path(stem, ".tif"); }

/// Write `raster` with `crs` and the vertical label, and with `crs` alone, and
/// check the label changed nothing but the vertical keys.
GeoTiffInfo write_labelled_and_compare(const GeoRaster<float>& raster,
                                       const crs::CoordinateSystem& cs,
                                       const crs::HeightLabel& label) {
    GeoTiffOptions plain;
    plain.crs = cs;
    const std::string plain_path = temp_tif("alphashape_vh_plain_");
    write_geotiff(plain_path, raster, plain);

    GeoTiffOptions labelled = plain;
    labelled.vertical_epsg = label.vertical_cs_type;
    labelled.vertical_citation = label.citation;
    labelled.vertical_units = label.units;
    const std::string path = temp_tif("alphashape_vh_label_");
    write_geotiff(path, raster, labelled);

    const GeoTiffInfo before = read_geotiff_info(plain_path);
    const GeoTiffInfo after = read_geotiff_info(path);
    // Metadata only: the same pixels, grid, nodata and horizontal CRS.
    EXPECT_EQ(read_geotiff_float(path).data, read_geotiff_float(plain_path).data);
    EXPECT_EQ(after.grid, before.grid);
    EXPECT_EQ(after.epsg, before.epsg);
    EXPECT_EQ(after.nodata, before.nodata);
    EXPECT_TRUE(before.vertical_citation.empty());
    EXPECT_EQ(before.vertical_epsg, 0);
    if (after.crs.has_value() && before.crs.has_value()) {
        EXPECT_TRUE(after.crs->is_equivalent_to(*before.crs));
    }
    std::error_code ec;
    fs::remove(plain_path, ec);
    fs::remove(path, ec);
    return after;
}

/// The first compound CRS this PROJ data set has.
std::optional<crs::CoordinateSystem> any_compound_crs() {
    for (const int code : {7405, 7406, 5498, 7416}) {
        try {
            crs::CoordinateSystem cs = crs::CoordinateSystem::from_epsg(code);
            if (cs.kind() == crs::CrsKind::Compound) {
                return cs;
            }
        } catch (const Error&) {
            // not in this data set
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Labels
// ---------------------------------------------------------------------------

TEST(VerticalHeights, EllipsoidalWgs84Label) {
    for (const int code : {4326, 32632}) {
        const crs::HeightLabel label = elevation::label_heights(epsg_crs(code));
        EXPECT_TRUE(label.ellipsoidal) << code;
        EXPECT_EQ(label.text, "heights: ellipsoidal (WGS 84)") << code;
        EXPECT_EQ(label.vertical_cs_type, crs::kVertCsWgs84Ellipsoid) << code;
        EXPECT_EQ(label.citation, "WGS 84 ellipsoidal height") << code;
        EXPECT_EQ(label.units, crs::kUnitMetre) << code;
    }
}

TEST(VerticalHeights, EllipsoidalLabelNamesAnotherDatum) {
    const crs::HeightLabel label = elevation::label_heights(epsg_crs(25832));
    EXPECT_TRUE(label.ellipsoidal);
    EXPECT_EQ(label.text, "heights: ellipsoidal (ETRS89 / UTM zone 32N)");
    // Not WGS 84, so not GeoTIFF's WGS 84 ellipsoid code: user-defined + citation.
    EXPECT_EQ(label.vertical_cs_type, crs::kGeoKeyUserDefined);
    EXPECT_NE(label.citation.find("ETRS89"), std::string::npos);
}

TEST(VerticalHeights, LocalFrameHasNoLabel) {
    const crs::HeightLabel label = elevation::label_heights(CRS{});
    EXPECT_FALSE(label.labelled());
    EXPECT_EQ(label.text, "heights: local (not georeferenced)");
}

TEST(VerticalHeights, VerticalDatumOnAChunkCrsDoesNotRelabelEllipsoidalHeights) {
    // The vertical datum of a chunk CRS belongs to reference data; the heights a
    // DEM or cloud holds stay ellipsoidal, and the label must say so.
    CRS crs = epsg_crs(32632);
    crs.vertical = egm96();
    const crs::HeightLabel label = elevation::label_heights(crs);
    EXPECT_TRUE(label.ellipsoidal);
    EXPECT_EQ(label.vertical_cs_type, crs::kVertCsWgs84Ellipsoid);
}

TEST(VerticalHeights, ConvertedLabelNamesTheDatum) {
    const crs::VerticalCrs datum = egm96();
    ASSERT_EQ(crs::lookup_vertical_crs(datum).epsg, 5773);
    const crs::HeightLabel label = elevation::label_heights(epsg_crs(4326), &datum);
    EXPECT_FALSE(label.ellipsoidal);
    EXPECT_EQ(label.text, "heights: EGM96 height");
    EXPECT_EQ(label.vertical_cs_type, 5773);
    EXPECT_EQ(label.citation, "EGM96 height");
    EXPECT_EQ(label.units, crs::kUnitMetre);
}

TEST(VerticalHeights, VerticalCrsTextResolves) {
    EXPECT_EQ(crs::vertical_crs_from_text("EPSG:5773").name, "EGM96 height");
    EXPECT_EQ(crs::vertical_crs_from_text("5773").name, "EGM96 height");
    EXPECT_EQ(crs::vertical_crs_from_text(" egm96 ").name, "EGM96 height");
    EXPECT_EQ(crs::vertical_crs_from_text("EGM2008").name, "EGM2008 height");
    EXPECT_THROW(crs::vertical_crs_from_text("not a vertical crs"), ValueError);
    EXPECT_THROW(crs::vertical_crs_from_text(""), ValueError);
}

TEST(VerticalHeights, CompoundLabelUsesItsVerticalPart) {
    const std::optional<crs::CoordinateSystem> cs = any_compound_crs();
    if (!cs) {
        GTEST_SKIP() << "no compound CRS in this PROJ data set";
    }
    const std::optional<crs::VerticalCrsLookup> part = crs::compound_vertical_component(*cs);
    ASSERT_TRUE(part.has_value());
    ASSERT_GT(part->epsg, 0) << part->proj_name;
    const crs::HeightLabel label = elevation::label_heights(*cs);
    EXPECT_FALSE(label.ellipsoidal);
    EXPECT_EQ(label.text, "heights: " + part->proj_name);
    EXPECT_EQ(label.vertical_cs_type, part->epsg);
    EXPECT_EQ(label.citation, part->proj_name);
}

// ---------------------------------------------------------------------------
// DEM GeoTIFF round trips
// ---------------------------------------------------------------------------

TEST(VerticalHeights, GeoTiffEllipsoidalLabelRoundTrip) {
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    const crs::HeightLabel label = elevation::label_heights(utm);
    const GeoTiffInfo info =
        write_labelled_and_compare(ramp_raster(8, 6, 500000.0, 5000000.0, 1.0), utm, label);
    EXPECT_EQ(info.epsg, 32632);
    EXPECT_EQ(info.vertical_epsg, crs::kVertCsWgs84Ellipsoid);
    EXPECT_EQ(info.vertical_citation, "WGS 84 ellipsoidal height");
    EXPECT_EQ(info.vertical_units, crs::kUnitMetre);
}

TEST(VerticalHeights, GeoTiffOtherDatumLabelRoundTrip) {
    const crs::CoordinateSystem etrs = crs::CoordinateSystem::from_epsg(25832);
    const GeoTiffInfo info = write_labelled_and_compare(
        ramp_raster(8, 6, 500000.0, 5000000.0, 1.0), etrs, elevation::label_heights(etrs));
    EXPECT_EQ(info.epsg, 25832);
    EXPECT_EQ(info.vertical_epsg, 0);  // 32767 reads back as user-defined
    EXPECT_TRUE(info.vertical_user_defined);
    EXPECT_NE(info.vertical_citation.find("ETRS89"), std::string::npos);
}

TEST(VerticalHeights, GeoTiffCompoundLabelRoundTrip) {
    const std::optional<crs::CoordinateSystem> cs = any_compound_crs();
    if (!cs) {
        GTEST_SKIP() << "no compound CRS in this PROJ data set";
    }
    const crs::HeightLabel label = elevation::label_heights(*cs);
    ASSERT_GT(label.vertical_cs_type, 0);
    const GeoTiffInfo info =
        write_labelled_and_compare(ramp_raster(8, 6, 400000.0, 300000.0, 10.0), *cs, label);
    EXPECT_EQ(info.vertical_epsg, label.vertical_cs_type);
    EXPECT_EQ(info.vertical_citation, label.citation);
    EXPECT_EQ(info.vertical_units, crs::kUnitMetre);
    // The compound CRS itself still travels as WKT2 in the citation.
    ASSERT_TRUE(info.crs.has_value());
    EXPECT_TRUE(info.crs->is_equivalent_to(*cs));
}

TEST(VerticalHeights, GeoTiffConvertedLabelRoundTrip) {
    const crs::VerticalCrs datum = egm96();
    const crs::CoordinateSystem wgs = crs::CoordinateSystem::from_epsg(4326);
    const GeoTiffInfo info = write_labelled_and_compare(
        ramp_raster(8, 6, 10.0, 45.0, 0.001), wgs, elevation::label_heights(wgs, &datum));
    EXPECT_EQ(info.epsg, 4326);
    EXPECT_EQ(info.vertical_epsg, 5773);
    EXPECT_EQ(info.vertical_citation, "EGM96 height");
}

// ---------------------------------------------------------------------------
// Conversion
// ---------------------------------------------------------------------------

TEST(VerticalHeights, GeographicDemSubtractsTheUndulationAtEveryCell) {
    const std::shared_ptr<const crs::GeoidGrid> grid = crs::GeoidGrid::open(subset_grid());
    const elevation::HeightConverter converter =
        elevation::HeightConverter::create({"", subset_grid()}, "test");
    EXPECT_EQ(converter.vertical().name, "egm96_subset height");

    GeoRaster<float> raster = flat_raster(5, 4, 10.25, 45.5, 0.125, 100.0F);
    raster.at(2, 1) = -32767.0F;  // nodata stays
    elevation::convert_dem_heights(raster, crs::CoordinateSystem::from_epsg(4326), -32767.0F,
                                   converter, "test");
    for (int row = 0; row < raster.grid.height; ++row) {
        for (int col = 0; col < raster.grid.width; ++col) {
            if (col == 2 && row == 1) {
                EXPECT_EQ(raster.at(col, row), -32767.0F);
                continue;
            }
            const Eigen::Vector2d c = raster.grid.pixel_center(col, row);
            const std::optional<double> n = grid->undulation(c.x(), c.y());
            ASSERT_TRUE(n.has_value());
            EXPECT_NEAR(raster.at(col, row), 100.0 - *n, 1e-3) << col << "," << row;
        }
    }
    // The shift is real, not a rounding: N is tens of metres here.
    EXPECT_GT(std::abs(100.0 - static_cast<double>(raster.at(0, 0))), 10.0);
}

TEST(VerticalHeights, ProjectedDemSubtractsTheUndulationAtItsGeographicPosition) {
    const std::shared_ptr<const crs::GeoidGrid> grid = crs::GeoidGrid::open(subset_grid());
    const elevation::HeightConverter converter =
        elevation::HeightConverter::create({"", subset_grid()}, "test");
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    const crs::CrsTransform to_geographic =
        crs::CrsTransform::create(utm, crs::CoordinateSystem::from_epsg(4979));

    GeoRaster<float> raster = flat_raster(6, 5, 500000.0, 5000000.0, 25.0, 250.0F);
    elevation::convert_dem_heights(raster, utm, -32767.0F, converter, "test");
    for (int row = 0; row < raster.grid.height; ++row) {
        for (int col = 0; col < raster.grid.width; ++col) {
            const Eigen::Vector2d c = raster.grid.pixel_center(col, row);
            const std::optional<crs::CrsPoint> geo =
                to_geographic.forward(crs::CrsPoint{c.x(), c.y(), 0.0});
            ASSERT_TRUE(geo.has_value());
            const std::optional<double> n = grid->undulation(geo->x, geo->y);
            ASSERT_TRUE(n.has_value());
            EXPECT_NEAR(raster.at(col, row), 250.0 - *n, 1e-3) << col << "," << row;
        }
    }
}

/// The converter for an EPSG vertical CRS, or nullopt (with the reason in
/// `why`) when PROJ cannot supply its geoid on this machine.
std::optional<elevation::HeightConverter> epsg_converter(const char* text, std::string* why) {
    try {
        return elevation::HeightConverter::create({text, ""}, "test");
    } catch (const Error& error) {
        *why = error.what();
        return std::nullopt;
    }
}

TEST(VerticalHeights, EpsgVerticalCrsMatchesTheBundledEgm96Subset) {
    std::string why;
    const std::optional<elevation::HeightConverter> converter = epsg_converter("EPSG:5773", &why);
    if (!converter) {
        GTEST_SKIP() << "PROJ has no EGM96 grid here: " << why;
    }
    EXPECT_EQ(converter->vertical().name, "EGM96 height");
    // Cell centres on whole degrees, where the 1-degree subset and PROJ's 0.25
    // degree grid both hold the NGA node value, so the two agree to the data.
    const std::shared_ptr<const crs::GeoidGrid> grid = crs::GeoidGrid::open(subset_grid());
    GeoRaster<float> raster = flat_raster(3, 3, 8.5, 45.5, 1.0, 300.0F);
    elevation::convert_dem_heights(raster, crs::CoordinateSystem::from_epsg(4326), -32767.0F,
                                   *converter, "test");
    for (int row = 0; row < raster.grid.height; ++row) {
        for (int col = 0; col < raster.grid.width; ++col) {
            const Eigen::Vector2d c = raster.grid.pixel_center(col, row);
            const std::optional<double> n = grid->undulation(c.x(), c.y());
            ASSERT_TRUE(n.has_value());
            EXPECT_GT(std::abs(*n), 1.0) << "the subset should show a real geoid height here";
            EXPECT_NEAR(raster.at(col, row), 300.0 - *n, 2e-2) << col << "," << row;
        }
    }
}

TEST(VerticalHeights, MissingGridIsAnErrorNeverZero) {
    // A grid file that does not exist.
    try {
        elevation::HeightConverter::create({"", (kFixtureDir / "no_such_geoid.tif").string()},
                                           "ExportDem");
        FAIL() << "a missing geoid_grid must throw";
    } catch (const Error& error) {
        const std::string text = error.what();
        EXPECT_NE(text.find("geoid_grid"), std::string::npos) << text;
        EXPECT_NE(text.find("no_such_geoid.tif"), std::string::npos) << text;
    }
    // An EPSG vertical CRS: either PROJ has its grid and N is a real geoid height,
    // or the converter refuses naming the grid. Never a converter that shifts by 0.
    std::string why;
    const std::optional<elevation::HeightConverter> converter = epsg_converter("EPSG:5773", &why);
    if (converter) {
        const std::optional<double> n = converter->undulation(10.0, 45.0);
        ASSERT_TRUE(n.has_value());
        const std::optional<double> expected =
            crs::GeoidGrid::open(subset_grid())->undulation(10.0, 45.0);
        ASSERT_TRUE(expected.has_value());
        EXPECT_GT(std::abs(*n), 1.0);
        EXPECT_NEAR(*n, *expected, 2e-2);
    } else {
        EXPECT_NE(why.find("grid"), std::string::npos) << why;
    }
    // Text that is not a vertical CRS.
    EXPECT_THROW(elevation::HeightConverter::create({"EPSG:4326", ""}, "ExportDem"), ValueError);
}

TEST(VerticalHeights, LocalFrameCannotBeConverted) {
    const elevation::HeightConverter converter =
        elevation::HeightConverter::create({"", subset_grid()}, "test");
    GeoRaster<float> raster = flat_raster(3, 3, 0.0, 3.0, 1.0, 10.0F);
    EXPECT_THROW(elevation::convert_dem_heights(raster, crs::CoordinateSystem::local(),
                                                -32767.0F, converter, "test"),
                 ValueError);
}

// ---------------------------------------------------------------------------
// ExportDem
// ---------------------------------------------------------------------------

Document document_with_dem(int epsg, const GeoRaster<float>& raster) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Chunk 1");
    document.set_active_chunk_id(chunk.id());
    ElevationAsset& asset = chunk.add_elevation("dem");
    asset.data->raster = raster;
    asset.data->nodata = -32767.0F;
    asset.data->set_epsg(epsg);
    return document;
}

void export_dem(Document& document, const std::string& path,
                const std::vector<std::pair<std::string, ParamValue>>& extra) {
    Params params = make_params(builtin_registry().require("ExportDem"));
    params.set("path", ParamValue{path});
    for (const auto& [name, value] : extra) {
        params.set(name, value);
    }
    run_task(builtin_registry(), document, "ExportDem", params);
}

TEST(VerticalHeights, ExportDemLabelsEllipsoidalHeightsByDefault) {
    const GeoRaster<float> source = ramp_raster(6, 5, 10.25, 45.5, 0.125);
    Document document = document_with_dem(4326, source);
    const std::string path = temp_tif("alphashape_vh_export_");
    export_dem(document, path, {});

    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.epsg, 4326);
    EXPECT_EQ(info.vertical_epsg, crs::kVertCsWgs84Ellipsoid);
    EXPECT_EQ(info.vertical_citation, "WGS 84 ellipsoidal height");
    EXPECT_EQ(info.vertical_units, crs::kUnitMetre);
    // The labelling never touches the numbers.
    const GeoRaster<float> back = read_geotiff_float(path);
    EXPECT_EQ(back.data, source.data);
    EXPECT_EQ(back.grid, source.grid);
    fs::remove(path);
}

TEST(VerticalHeights, ExportDemOfALocalDemWritesNoVerticalKeys) {
    Document document = document_with_dem(0, ramp_raster(4, 4, 0.0, 4.0, 1.0));
    const std::string path = temp_tif("alphashape_vh_local_");
    export_dem(document, path, {});
    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.vertical_epsg, 0);
    EXPECT_FALSE(info.vertical_user_defined);
    EXPECT_TRUE(info.vertical_citation.empty());
    EXPECT_EQ(info.vertical_units, 0);
    fs::remove(path);
}

TEST(VerticalHeights, ExportDemConvertsThroughAGeoidGrid) {
    const std::shared_ptr<const crs::GeoidGrid> grid = crs::GeoidGrid::open(subset_grid());
    const GeoRaster<float> source = ramp_raster(6, 5, 10.25, 45.5, 0.125);
    Document document = document_with_dem(4326, source);
    const std::string path = temp_tif("alphashape_vh_convert_");
    export_dem(document, path, {{"geoid_grid", ParamValue{subset_grid()}}});

    const GeoRaster<float> back = read_geotiff_float(path);
    ASSERT_EQ(back.grid, source.grid);
    for (int row = 0; row < back.grid.height; ++row) {
        for (int col = 0; col < back.grid.width; ++col) {
            const Eigen::Vector2d c = back.grid.pixel_center(col, row);
            const std::optional<double> n = grid->undulation(c.x(), c.y());
            ASSERT_TRUE(n.has_value());
            EXPECT_NEAR(back.at(col, row), static_cast<double>(source.at(col, row)) - *n, 1e-3);
        }
    }
    const GeoTiffInfo info = read_geotiff_info(path);
    EXPECT_EQ(info.epsg, 4326);
    EXPECT_TRUE(info.vertical_user_defined);  // a project grid has no EPSG code
    EXPECT_EQ(info.vertical_citation, "egm96_subset height");
    fs::remove(path);

    // Naming the datum gives the file its EPSG vertical code.
    Document named = document_with_dem(4326, source);
    export_dem(named, path,
               {{"geoid_grid", ParamValue{subset_grid()}}, {"vertical_crs", ParamValue{std::string("EGM96")}}});
    const GeoTiffInfo named_info = read_geotiff_info(path);
    EXPECT_EQ(named_info.vertical_epsg, 5773);
    EXPECT_EQ(named_info.vertical_citation, "EGM96 height");
    fs::remove(path);
}

TEST(VerticalHeights, ExportDemRefusesAMissingGeoidAndWritesNothing) {
    Document document = document_with_dem(4326, ramp_raster(4, 4, 10.0, 45.0, 0.1));
    const std::string path = temp_tif("alphashape_vh_missing_");
    EXPECT_THROW(export_dem(document, path,
                            {{"geoid_grid", ParamValue{(kFixtureDir / "absent.tif").string()}}}),
                 Error);
    EXPECT_FALSE(fs::exists(path));
    EXPECT_THROW(export_dem(document, path, {{"vertical_crs", ParamValue{std::string("nope")}}}),
                 ValueError);
    EXPECT_FALSE(fs::exists(path));
}

// ---------------------------------------------------------------------------
// LAS
// ---------------------------------------------------------------------------

PointCloud utm_cloud() {
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(500000.0, 5000000.0, 10.0),
                    Eigen::Vector3d(500010.0, 5000020.0, 12.5)};
    return cloud;
}

LasMetadata write_and_read(const crs::CoordinateSystem& cs, const crs::HeightLabel& label,
                           int version_minor, int point_format, const PointCloud& cloud) {
    const std::string path = platform::unique_temp_path("alphashape_vh_las_", ".las");
    LasWriteOptions options;
    options.version_minor = version_minor;
    options.point_format = point_format;
    options.crs = cs;
    options.heights = label;
    write_las(path, cloud, options);
    LasMetadata meta;
    const PointCloud back = read_las(path, &meta);
    EXPECT_EQ(back.points.size(), cloud.points.size());
    std::error_code ec;
    fs::remove(path, ec);
    return meta;
}

TEST(VerticalHeights, LasEllipsoidalLabelRoundTripsInBothRecordForms) {
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    const crs::HeightLabel label = elevation::label_heights(utm);
    // LAS 1.2 format 3: GeoTIFF keys. LAS 1.4 format 6: WKT.
    for (const auto& [minor, format] : {std::pair{2, 3}, std::pair{4, 6}}) {
        const LasMetadata meta = write_and_read(utm, label, minor, format, utm_cloud());
        EXPECT_TRUE(meta.crs.is_equivalent_to(utm)) << "format " << format;
        EXPECT_TRUE(meta.heights.ellipsoidal) << "format " << format;
        EXPECT_NE(meta.heights.text.find("ellipsoidal"), std::string::npos) << "format " << format;
        if (minor == 2) {
            EXPECT_EQ(meta.crs.epsg(), 32632);
            EXPECT_EQ(meta.heights.vertical_cs_type, crs::kVertCsWgs84Ellipsoid);
            EXPECT_EQ(meta.heights.citation, "WGS 84 ellipsoidal height");
            EXPECT_EQ(meta.heights.units, crs::kUnitMetre);
        } else {
            EXPECT_EQ(meta.heights.text, "heights: ellipsoidal (WGS 84)");
        }
    }
}

TEST(VerticalHeights, LasWithoutALabelStatesNothing) {
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    for (const auto& [minor, format] : {std::pair{2, 3}, std::pair{4, 6}}) {
        const LasMetadata meta = write_and_read(utm, crs::HeightLabel{}, minor, format, utm_cloud());
        EXPECT_TRUE(meta.crs.is_equivalent_to(utm));
        EXPECT_FALSE(meta.heights.labelled()) << "format " << format;
        EXPECT_TRUE(meta.heights.text.empty()) << "format " << format;
    }
}

TEST(VerticalHeights, LasVerticalDatumRoundTripsAsKeysAndAsCompoundWkt) {
    const crs::CoordinateSystem utm = crs::CoordinateSystem::from_epsg(32632);
    const crs::VerticalCrs datum = egm96();
    const crs::HeightLabel label = elevation::label_heights(utm, &datum);

    const LasMetadata keys = write_and_read(utm, label, 2, 3, utm_cloud());
    EXPECT_EQ(keys.crs.epsg(), 32632);
    EXPECT_FALSE(keys.heights.ellipsoidal);
    EXPECT_EQ(keys.heights.vertical_cs_type, 5773);
    EXPECT_EQ(keys.heights.citation, "EGM96 height");

    const LasMetadata wkt = write_and_read(utm, label, 4, 6, utm_cloud());
    ASSERT_TRUE(wkt.crs.is_set());
    EXPECT_EQ(wkt.crs.kind(), crs::CrsKind::Compound);
    EXPECT_FALSE(wkt.heights.ellipsoidal);
    EXPECT_EQ(wkt.heights.vertical_cs_type, 5773);
    EXPECT_EQ(wkt.heights.citation, "EGM96 height");
}

Document geographic_cloud_document(const crs::CoordinateSystem& label_crs, Chunk** out) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Geo");
    document.set_active_chunk_id(chunk.id());
    chunk.transform() = geo::enu_to_ecef(geo::Geodetic{9.0, 47.0, 400.0});
    chunk.set_coordinate_system(label_crs);
    PointCloud cloud;
    cloud.points = {Eigen::Vector3d(120.5, -80.25, 12.0), Eigen::Vector3d(-300.0, 410.125, -7.5),
                    Eigen::Vector3d(0.0, 0.0, 0.0)};
    chunk.point_cloud() = cloud;
    *out = &chunk;
    return document;
}

PointCloud export_cloud(Document& document, const std::vector<std::pair<std::string, ParamValue>>& extra,
                        LasMetadata* meta) {
    const std::string path = platform::unique_temp_path("alphashape_vh_task_", ".las");
    Params params = make_params(builtin_registry().require("ExportPointCloud"));
    params.set("path", ParamValue{path});
    params.set("format", ParamValue{std::string("las")});
    params.set("world_coordinates", ParamValue{true});
    for (const auto& [name, value] : extra) {
        params.set(name, value);
    }
    run_task(builtin_registry(), document, "ExportPointCloud", params);
    PointCloud back = read_las(path, meta);
    std::error_code ec;
    fs::remove(path, ec);
    return back;
}

TEST(VerticalHeights, ExportPointCloudLabelsEllipsoidalHeightsEvenWithAVerticalDatumOnTheChunk) {
    // The 33 m case: a chunk whose CRS names a geoid datum still exports
    // ellipsoidal heights, and the file must say so rather than imply the datum.
    Chunk* chunk = nullptr;
    Document document = geographic_cloud_document(
        crs::CoordinateSystem::from_epsg(4326).with_vertical(egm96()), &chunk);
    LasMetadata meta;
    const PointCloud back = export_cloud(document, {}, &meta);
    ASSERT_EQ(back.points.size(), 3U);
    EXPECT_TRUE(meta.heights.ellipsoidal);
    EXPECT_EQ(meta.heights.vertical_cs_type, crs::kVertCsWgs84Ellipsoid);
    for (std::size_t i = 0; i < back.points.size(); ++i) {
        const Eigen::Vector3d ecef =
            (chunk->transform() * chunk->point_cloud().points[i].homogeneous()).head<3>();
        EXPECT_NEAR(back.points[i].z(), geo::ecef_to_geodetic(ecef).height_m, 2e-3);
    }
}

TEST(VerticalHeights, ExportPointCloudConvertsThroughAGeoidGrid) {
    const std::shared_ptr<const crs::GeoidGrid> grid = crs::GeoidGrid::open(subset_grid());
    Chunk* chunk = nullptr;
    Document document =
        geographic_cloud_document(crs::CoordinateSystem::from_epsg(4326), &chunk);
    LasMetadata meta;
    const PointCloud back =
        export_cloud(document, {{"geoid_grid", ParamValue{subset_grid()}}}, &meta);
    ASSERT_EQ(back.points.size(), 3U);
    for (std::size_t i = 0; i < back.points.size(); ++i) {
        const Eigen::Vector3d ecef =
            (chunk->transform() * chunk->point_cloud().points[i].homogeneous()).head<3>();
        const geo::Geodetic g = geo::ecef_to_geodetic(ecef);
        const std::optional<double> n = grid->undulation(g.longitude_deg, g.latitude_deg);
        ASSERT_TRUE(n.has_value());
        EXPECT_NEAR(back.points[i].z(), g.height_m - *n, 2e-3) << i;
        EXPECT_NEAR(back.points[i].x(), g.longitude_deg, 1e-6) << i;
    }
    EXPECT_FALSE(meta.heights.ellipsoidal);
    EXPECT_EQ(meta.heights.citation, "egm96_subset height");
}

TEST(VerticalHeights, ExportPointCloudRefusesToConvertWithoutACrs) {
    Document document;
    Chunk& chunk = document.workspace().add_chunk("Local");
    document.set_active_chunk_id(chunk.id());
    chunk.point_cloud() = utm_cloud();
    LasMetadata meta;
    EXPECT_THROW(export_cloud(document, {{"geoid_grid", ParamValue{subset_grid()}}}, &meta),
                 ValueError);
}

}  // namespace
}  // namespace alphashape
