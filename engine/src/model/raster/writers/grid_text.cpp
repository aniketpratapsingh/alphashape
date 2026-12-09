#include "model/raster/writers/grid_text.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

void require_raster(const GeoRaster<float>& raster, const char* what) {
    if (raster.channels != 1 || raster.grid.width <= 0 || raster.grid.height <= 0 ||
        raster.data.size() != static_cast<std::size_t>(raster.grid.width) *
                                  static_cast<std::size_t>(raster.grid.height)) {
        throw ValueError(std::string(what) + ": the elevation raster is empty or inconsistent");
    }
}

bool is_nodata(float v, float nodata) { return !std::isfinite(v) || v == nodata; }

std::string general(double value, int digits) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.*g", digits, value);
    return buffer;
}

std::ofstream open_out(const std::string& path, bool binary) {
    std::ofstream out(path, binary ? (std::ios::binary | std::ios::trunc) : std::ios::trunc);
    if (!out) {
        throw ProjectIOError("cannot open '" + path + "' for writing");
    }
    return out;
}

void finish(std::ofstream& out, const std::string& path) {
    out.close();
    if (!out) {
        throw ProjectIOError("cannot write '" + path + "'");
    }
}

void check_digits(int digits) {
    if (digits < 1 || digits > 17) {
        throw ValueError("digits must be 1..17");
    }
}

}  // namespace

void write_asc_grid(const std::string& path, const GeoRaster<float>& raster, float nodata,
                    int digits) {
    require_raster(raster, "ASC export");
    check_digits(digits);
    const RasterGrid& g = raster.grid;
    std::ofstream out = open_out(path, false);
    out << "ncols " << g.width << "\n";
    out << "nrows " << g.height << "\n";
    out << "xllcorner " << general(g.origin_x, 17) << "\n";
    out << "yllcorner "
        << general(g.origin_y - static_cast<double>(g.height) * g.pixel_size_y, 17) << "\n";
    if (std::abs(g.pixel_size_x / g.pixel_size_y - 1.0) <= 1e-12) {
        out << "cellsize " << general(g.pixel_size_x, 17) << "\n";
    } else {
        out << "dx " << general(g.pixel_size_x, 17) << "\n";
        out << "dy " << general(g.pixel_size_y, 17) << "\n";
    }
    const std::string nodata_text = general(static_cast<double>(nodata), 9);
    out << "NODATA_value " << nodata_text << "\n";
    for (int r = 0; r < g.height; ++r) {
        std::string line;
        for (int c = 0; c < g.width; ++c) {
            const float v = raster.data[static_cast<std::size_t>(r) *
                                            static_cast<std::size_t>(g.width) +
                                        static_cast<std::size_t>(c)];
            if (c > 0) {
                line += ' ';
            }
            line += is_nodata(v, nodata) ? nodata_text : general(static_cast<double>(v), digits);
        }
        out << line << "\n";
    }
    finish(out, path);
}

void write_bil_grid(const std::string& path, const GeoRaster<float>& raster, float nodata) {
    require_raster(raster, "BIL export");
    const RasterGrid& g = raster.grid;
    std::vector<std::uint8_t> bytes;
    bytes.reserve(raster.data.size() * 4U);
    for (const float v : raster.data) {
        const float out_v = is_nodata(v, nodata) ? nodata : v;
        std::uint32_t bits = 0;
        std::memcpy(&bits, &out_v, sizeof(bits));
        // Little endian regardless of the host.
        bytes.push_back(static_cast<std::uint8_t>(bits & 0xFFU));
        bytes.push_back(static_cast<std::uint8_t>((bits >> 8U) & 0xFFU));
        bytes.push_back(static_cast<std::uint8_t>((bits >> 16U) & 0xFFU));
        bytes.push_back(static_cast<std::uint8_t>((bits >> 24U) & 0xFFU));
    }
    std::ofstream out = open_out(path, true);
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    finish(out, path);

    std::filesystem::path header(path);
    header.replace_extension(".hdr");
    std::ofstream hdr = open_out(header.string(), false);
    const int row_bytes = g.width * 4;
    hdr << "BYTEORDER      I\n";
    hdr << "LAYOUT         BIL\n";
    hdr << "NROWS          " << g.height << "\n";
    hdr << "NCOLS          " << g.width << "\n";
    hdr << "NBANDS         1\n";
    hdr << "NBITS          32\n";
    hdr << "BANDROWBYTES   " << row_bytes << "\n";
    hdr << "TOTALROWBYTES  " << row_bytes << "\n";
    hdr << "PIXELTYPE      FLOAT\n";
    hdr << "ULXMAP         " << general(g.origin_x + 0.5 * g.pixel_size_x, 17) << "\n";
    hdr << "ULYMAP         " << general(g.origin_y - 0.5 * g.pixel_size_y, 17) << "\n";
    hdr << "XDIM           " << general(g.pixel_size_x, 17) << "\n";
    hdr << "YDIM           " << general(g.pixel_size_y, 17) << "\n";
    hdr << "NODATA         " << general(static_cast<double>(nodata), 9) << "\n";
    finish(hdr, header.string());
}

void write_xyz_points(const std::string& path, const GeoRaster<float>& raster, float nodata,
                      int digits) {
    require_raster(raster, "XYZ export");
    check_digits(digits);
    const RasterGrid& g = raster.grid;
    std::ofstream out = open_out(path, false);
    for (int r = 0; r < g.height; ++r) {
        for (int c = 0; c < g.width; ++c) {
            const float v = raster.data[static_cast<std::size_t>(r) *
                                            static_cast<std::size_t>(g.width) +
                                        static_cast<std::size_t>(c)];
            if (is_nodata(v, nodata)) {
                continue;
            }
            const Eigen::Vector2d p = g.pixel_center(c, r);
            out << general(p.x(), 15) << ' ' << general(p.y(), 15) << ' '
                << general(static_cast<double>(v), digits) << '\n';
        }
    }
    finish(out, path);
}

}  // namespace alphashape
