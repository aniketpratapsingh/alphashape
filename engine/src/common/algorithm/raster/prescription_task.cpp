#include "common/algorithm/raster/prescription_task.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/indices.hpp"
#include "common/algorithm/raster/prescription.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

/// The index raster: a named preset (case-insensitive) or a calculator
/// expression. A preset maps its physical band names to the source's bands in
/// order, so NDVI over a 4-band file reads B1 as NIR and B2 as Red.
GeoRaster<float> evaluate_source(const BandImage& image, const std::string& index) {
    if (image.empty()) {
        throw ValueError("GeneratePrescriptionMap: the source raster is empty");
    }
    std::vector<const GeoRaster<float>*> bands;
    bands.reserve(image.planes.size());
    for (const GeoRaster<float>& plane : image.planes) {
        bands.push_back(&plane);
    }
    // A preset name is one of the built-in indices; anything else is treated
    // as an expression.
    for (const std::string& name : index_names()) {
        std::string lower_name = name;
        std::string lower_index = index;
        std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::transform(lower_index.begin(), lower_index.end(), lower_index.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (lower_name == lower_index) {
            return evaluate_index(name, bands, image.grid());
        }
    }
    return evaluate_raster_expression(index, bands, image.grid());
}

/// Parses the `breaks` StringList into ascending doubles.
std::vector<double> parse_breaks(const std::vector<std::string>& text) {
    std::vector<double> breaks;
    breaks.reserve(text.size());
    for (const std::string& item : text) {
        char* end = nullptr;
        const double value = std::strtod(item.c_str(), &end);
        if (end == item.c_str() || *end != '\0' || !std::isfinite(value)) {
            throw ValueError("GeneratePrescriptionMap: break '" + item + "' is not a number");
        }
        breaks.push_back(value);
    }
    return breaks;
}

/// A palette-coloured RGBA raster of the zone labels: zone k maps to the k-th
/// stop of the "spectral" ramp, nodata is transparent.
GeoRaster<std::uint8_t> zone_rgba(const GeoRaster<float>& zones, int zone_count) {
    const std::vector<elevation::RampStop> stops = elevation::palette_stops("spectral");
    GeoRaster<std::uint8_t> out;
    out.grid = zones.grid;
    out.channels = 4;
    out.data.assign(static_cast<std::size_t>(zones.grid.width) *
                        static_cast<std::size_t>(zones.grid.height) * 4U,
                    0);
    for (std::size_t i = 0; i < zones.data.size(); ++i) {
        const float v = zones.data[i];
        std::uint8_t* pixel = out.data.data() + i * 4U;
        if (!std::isfinite(v)) {
            continue;  // transparent
        }
        const int zone = static_cast<int>(v);
        const double t = zone_count > 1
                             ? static_cast<double>(zone - 1) /
                                   static_cast<double>(zone_count - 1)
                             : 0.0;
        const elevation::Rgb colour = elevation::ramp_colour(stops, t);
        pixel[0] = colour[0];
        pixel[1] = colour[1];
        pixel[2] = colour[2];
        pixel[3] = 255;
    }
    return out;
}

}  // namespace

void GeneratePrescriptionMapTask::declare_params(Params& params) const {
    params.declare({"index", ParamType::String, std::string{"NDVI"},
                    "A built-in index name (NDVI, GNDVI, NDRE, EVI, SAVI) or a raster "
                    "calculator expression over B1..B8."});
    params.declare({"source", ParamType::String, std::string{},
                    "Path to the multiband GeoTIFF the index is evaluated over."});
    ParamSpec zones{"zones", ParamType::Int, std::int64_t{3},
                    "Number of management zones when `breaks` is empty."};
    zones.minimum = std::int64_t{2};
    params.declare(zones);
    params.declare({"breaks", ParamType::StringList, std::vector<std::string>{},
                    "Ascending index thresholds that override the quantiles; the zone count "
                    "becomes breaks.size() + 1."});
    params.declare({"path", ParamType::String, std::string{},
                    "Output GeoTIFF path for the zone raster."});
}

std::vector<Stage> GeneratePrescriptionMapTask::stages() const {
    return {Stage{"index", 0}, Stage{"zones", 0}, Stage{"write", 0}};
}

void GeneratePrescriptionMapTask::apply(Document& document, Params& params,
                                        const Progress& progress) {
    progress.update("index", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("GeneratePrescriptionMap needs an active chunk");
    }
    const std::string source = params.get_string("source");
    if (source.empty()) {
        throw ValueError("GeneratePrescriptionMap: `source` is required");
    }
    const std::string path = params.get_string("path");
    if (path.empty()) {
        throw ValueError("GeneratePrescriptionMap: `path` is required");
    }
    const BandImage image = read_band_image(source);
    const GeoRaster<float> index = evaluate_source(image, params.get_string("index"));
    progress.update("index", 1.0);

    progress.update("zones", 0.0);
    PrescriptionOptions options;
    const std::int64_t zones = params.get_int("zones");
    if (zones > std::numeric_limits<int>::max()) {
        throw ValueError("GeneratePrescriptionMap: zones is out of range");
    }
    options.zones = static_cast<int>(zones);
    options.breaks = parse_breaks(params.get_string_list("breaks"));
    const PrescriptionResult result = build_prescription(index, options);
    progress.update("zones", 1.0);

    progress.update("write", 0.0);
    const int zone_count = static_cast<int>(result.zones.size());
    GeoTiffOptions file_options;
    try {
        const GeoTiffInfo info = read_geotiff_info(source);
        file_options.epsg = info.epsg;
        if (info.crs.has_value()) {
            file_options.crs = info.crs;
        }
    } catch (const ProjectIOError&) {
        // No readable CRS: write the zone raster in the local frame.
    }
    write_geotiff(path, zone_rgba(result.zone_raster, zone_count), file_options);

    // Replace any previous prescription layer, then add the new polygons.
    std::vector<Shape>& features = chunk->shapes().features;
    features.erase(std::remove_if(features.begin(), features.end(),
                                  [](const Shape& shape) {
                                      return shape.layer == kPrescriptionLayer;
                                  }),
                   features.end());
    for (const Shape& polygon : result.polygons) {
        Shape shape = polygon;
        shape.id = chunk->allocate_id();
        features.push_back(std::move(shape));
    }
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "GeneratePrescriptionMap: " << zone_count << " zones, "
                            << result.polygons.size() << " polygons -> " << path;
    }
}

}  // namespace alphashape
