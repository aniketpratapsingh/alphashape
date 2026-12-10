#include "common/algorithm/ortho/pansharpen_task.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "base/utils/log.hpp"
#include "common/algorithm/ortho/pansharpen.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geotiff.hpp"

namespace alphashape {
namespace {

/// The pan band as a single-channel float plane. A GeoTIFF path is read as a
/// band image and reduced to grey (the mean of its bands); an empty path uses
/// the chunk's active orthomosaic, whose RGB is averaged and whose alpha 0
/// cells become NaN.
GeoRaster<float> load_pan(const std::string& path, const Chunk& chunk) {
    if (!path.empty()) {
        const BandImage image = read_band_image(path);
        if (image.empty()) {
            throw ValueError("PansharpenOrthomosaic: the panchromatic raster is empty");
        }
        GeoRaster<float> pan;
        pan.grid = image.grid();
        pan.channels = 1;
        pan.data.assign(static_cast<std::size_t>(pan.grid.width) *
                            static_cast<std::size_t>(pan.grid.height),
                        0.0F);
        const double inv = 1.0 / static_cast<double>(image.bands);
        for (const GeoRaster<float>& plane : image.planes) {
            for (std::size_t i = 0; i < pan.data.size(); ++i) {
                pan.data[i] += static_cast<float>(static_cast<double>(plane.data[i]) * inv);
            }
        }
        return pan;
    }
    const std::int32_t wanted = chunk.active_orthomosaic_id();
    const OrthomosaicAsset* asset = find_asset(chunk.orthomosaics(), wanted);
    if (asset == nullptr || !asset->data || asset->data->empty()) {
        throw Error("PansharpenOrthomosaic: no panchromatic path and no orthomosaic to use");
    }
    const Orthomosaic& ortho = *asset->data;
    const GeoRaster<std::uint8_t>& raster = ortho.raster;
    GeoRaster<float> pan;
    pan.grid = raster.grid;
    pan.channels = 1;
    pan.data.assign(static_cast<std::size_t>(raster.grid.width) *
                        static_cast<std::size_t>(raster.grid.height),
                    std::numeric_limits<float>::quiet_NaN());
    const int channels = raster.channels;
    for (std::size_t i = 0; i < pan.data.size(); ++i) {
        const std::size_t base = i * static_cast<std::size_t>(channels);
        if (channels >= 4 && raster.data[base + 3] == 0) {
            continue;  // transparent: nodata
        }
        double sum = 0.0;
        const int colour = std::min(channels, 3);
        for (int c = 0; c < colour; ++c) {
            sum += static_cast<double>(raster.data[base + static_cast<std::size_t>(c)]);
        }
        pan.data[i] = static_cast<float>(sum / static_cast<double>(colour));
    }
    return pan;
}

/// Resamples every multispectral band onto the pan grid.
std::vector<GeoRaster<float>> align_to_pan(const BandImage& image, const RasterGrid& pan_grid) {
    std::vector<GeoRaster<float>> ms;
    ms.reserve(image.planes.size());
    for (const GeoRaster<float>& plane : image.planes) {
        if (plane.grid == pan_grid) {
            ms.push_back(plane);
        } else {
            ms.push_back(ortho::resample_plane(plane, pan_grid));
        }
    }
    return ms;
}

/// The CRS a source GeoTIFF records, best effort: the multiband reader accepts
/// 1-8 bands while the info reader accepts 1/3/4, so a 2-band source has no
/// readable CRS and the output simply records none.
GeoTiffOptions source_options(const std::string& path) {
    GeoTiffOptions options;
    try {
        const GeoTiffInfo info = read_geotiff_info(path);
        options.epsg = info.epsg;
        if (info.crs.has_value()) {
            options.crs = info.crs;
        }
    } catch (const ProjectIOError&) {
        // No readable CRS: write the fused stack in the local frame.
    }
    return options;
}

}  // namespace

void PansharpenOrthomosaicTask::declare_params(Params& params) const {
    params.declare({"multispectral", ParamType::String, std::string{},
                    "Path to the multiband multispectral GeoTIFF (1-8 bands)."});
    params.declare({"panchromatic", ParamType::String, std::string{},
                    "Path to the panchromatic GeoTIFF. Empty uses the chunk's active "
                    "orthomosaic reduced to grey."});
    ParamSpec method{"method", ParamType::String, std::string{"gram_schmidt"},
                     "Fusion method: brovey, gram_schmidt or pca."};
    method.choices = {"brovey", "gram_schmidt", "pca"};
    params.declare(method);
    params.declare({"coalign", ParamType::Bool, true,
                    "Estimate and remove a subpixel shift between the pan and the "
                    "multispectral intensity before fusing."});
    ParamSpec blur{"blur_sigma", ParamType::Float, 1.0,
                   "Standard deviation of the Gaussian that builds the simulated "
                   "low-resolution pan for gram_schmidt, in pan pixels."};
    blur.minimum = 0.0;
    params.declare(blur);
    params.declare({"path", ParamType::String, std::string{},
                    "Output GeoTIFF path for the fused stack."});
}

std::vector<Stage> PansharpenOrthomosaicTask::stages() const {
    return {Stage{"load", 0}, Stage{"fuse", 0}, Stage{"write", 0}};
}

void PansharpenOrthomosaicTask::apply(Document& document, Params& params,
                                      const Progress& progress) {
    progress.update("load", 0.0);
    Chunk* chunk = document.active_chunk();
    if (chunk == nullptr) {
        throw Error("PansharpenOrthomosaic needs an active chunk");
    }
    const std::string ms_path = params.get_string("multispectral");
    if (ms_path.empty()) {
        throw ValueError("PansharpenOrthomosaic: `multispectral` is required");
    }
    const std::string pan_path = params.get_string("panchromatic");
    const std::string out_path = params.get_string("path");
    if (out_path.empty()) {
        throw ValueError("PansharpenOrthomosaic: `path` is required");
    }
    ortho::PansharpenOptions options;
    options.method = ortho::parse_pansharpen_method(params.get_string("method"));
    options.coalign = params.get_bool("coalign");
    options.blur_sigma = params.get_float("blur_sigma");

    const BandImage image = read_band_image(ms_path);
    if (image.empty()) {
        throw ValueError("PansharpenOrthomosaic: the multispectral raster is empty");
    }
    const GeoRaster<float> pan = load_pan(pan_path, *chunk);
    const std::vector<GeoRaster<float>> ms = align_to_pan(image, pan.grid);
    progress.update("load", 1.0);

    progress.update("fuse", 0.0);
    const std::vector<GeoRaster<float>> fused = ortho::pansharpen(ms, pan, options);
    progress.update("fuse", 1.0);

    progress.update("write", 0.0);
    const GeoTiffOptions file_options = source_options(ms_path);
    write_geotiff_multiband(out_path, fused, file_options);
    progress.update("write", 1.0);

    if (Log::enabled(LogLevel::Info)) {
        log(LogLevel::Info) << "PansharpenOrthomosaic: " << fused.size() << " bands, "
                            << pan.grid.width << "x" << pan.grid.height << " cells, method "
                            << ortho::pansharpen_method_name(options.method) << " -> "
                            << out_path;
    }
}

}  // namespace alphashape
