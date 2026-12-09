#include "model/raster/writers/xyz.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "base/io/xml_writer.hpp"
#include "base/utils/error.hpp"

namespace alphashape {
namespace {

namespace fs = std::filesystem;

void write_text(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) {
        throw ProjectIOError("cannot write '" + path.string() + "'");
    }
}

std::string num(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.12g", value);
    return buffer;
}

const char* profile_name(TileProfile profile) {
    switch (profile) {
        case TileProfile::Mercator: return "mercator";
        case TileProfile::Geodetic: return "geodetic";
        case TileProfile::Source: return "source";
    }
    return "source";
}

std::string scheme_json(const PyramidInfo& info, bool tms_rows) {
    const TileScheme& s = info.scheme;
    std::string j = "{\n";
    j += std::string("  \"scheme\": \"") + (tms_rows ? "tms" : "xyz") + "\",\n";
    j += std::string("  \"profile\": \"") + profile_name(s.profile) + "\",\n";
    j += "  \"epsg\": " + std::to_string(s.epsg) + ",\n";
    j += "  \"tile_size\": " + std::to_string(s.tile_size) + ",\n";
    j += std::string("  \"format\": \"") + tile_extension(info.format) + "\",\n";
    j += std::string("  \"content\": \"") + (info.elevation ? "terrain-rgb" : "imagery") + "\",\n";
    j += "  \"min_zoom\": " + std::to_string(info.min_zoom) + ",\n";
    j += "  \"max_zoom\": " + std::to_string(info.max_zoom) + ",\n";
    j += "  \"origin\": [" + num(s.origin_x) + ", " + num(s.origin_y) + "],\n";
    j += "  \"tile_span_zoom0\": " + num(s.span0) + ",\n";
    j += "  \"matrix_zoom0\": [" + std::to_string(s.matrix_width0) + ", " +
         std::to_string(s.matrix_height0) + "],\n";
    j += "  \"bounds\": [" + num(info.data_bounds.min_x) + ", " + num(info.data_bounds.min_y) +
         ", " + num(info.data_bounds.max_x) + ", " + num(info.data_bounds.max_y) + "],\n";
    j += "  \"zooms\": [\n";
    for (std::size_t i = 0; i < info.zooms.size(); ++i) {
        const ZoomInfo& z = info.zooms[i];
        j += "    {\"z\": " + std::to_string(z.z) + ", \"tile_x0\": " + std::to_string(z.tile_x0) +
             ", \"tile_y0\": " + std::to_string(z.tile_y0) + ", \"tiles_x\": " +
             std::to_string(z.tiles_x) + ", \"tiles_y\": " + std::to_string(z.tiles_y) +
             ", \"tiles\": " + std::to_string(z.tiles_written) + "}";
        j += i + 1 < info.zooms.size() ? ",\n" : "\n";
    }
    j += "  ]\n}\n";
    return j;
}

std::string tile_map_resource(const PyramidInfo& info, const std::string& title) {
    const TileScheme& s = info.scheme;
    const double bottom = s.origin_y - static_cast<double>(s.matrix_height0) * s.span0;
    XmlWriter xml;
    xml.open("TileMap", {{"version", "1.0.0"}, {"tilemapservice", "http://tms.osgeo.org/1.0.0"}});
    xml.element("Title", title);
    xml.element("Abstract", "");
    xml.element("SRS", s.epsg == 0 ? std::string() : "EPSG:" + std::to_string(s.epsg));
    xml.empty("BoundingBox", {{"minx", num(info.data_bounds.min_x)},
                              {"miny", num(info.data_bounds.min_y)},
                              {"maxx", num(info.data_bounds.max_x)},
                              {"maxy", num(info.data_bounds.max_y)}});
    xml.empty("Origin", {{"x", num(s.origin_x)}, {"y", num(bottom)}});
    xml.empty("TileFormat", {{"width", std::to_string(s.tile_size)},
                             {"height", std::to_string(s.tile_size)},
                             {"mime-type", tile_mime_type(info.format)},
                             {"extension", tile_extension(info.format)}});
    const char* profile = s.profile == TileProfile::Mercator
                              ? "global-mercator"
                              : (s.profile == TileProfile::Geodetic ? "global-geodetic" : "none");
    xml.open("TileSets", {{"profile", profile}});
    for (const ZoomInfo& z : info.zooms) {
        xml.empty("TileSet", {{"href", std::to_string(z.z)},
                              {"units-per-pixel", num(s.pixel_size(z.z))},
                              {"order", std::to_string(z.z)}});
    }
    xml.close();
    xml.close();
    return xml.str();
}

}  // namespace

PyramidInfo write_xyz_tree(const std::string& directory, const PyramidProducer& produce,
                           const XyzOptions& options) {
    const fs::path root(directory);
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        throw ProjectIOError("cannot create tile directory '" + directory + "': " + ec.message());
    }
    // Every profile's matrix is one tile high at zoom 0, so a TMS row is
    // 2^z - 1 - y.
    const PyramidInfo info = produce([&](int z, int x, int y,
                                         const std::vector<std::uint8_t>& bytes) {
        const std::int64_t row = options.tms_rows ? ((static_cast<std::int64_t>(1) << z) - 1 - y) : y;
        const fs::path dir = root / std::to_string(z) / std::to_string(x);
        std::error_code mk;
        fs::create_directories(dir, mk);
        if (mk) {
            throw ProjectIOError("cannot create '" + dir.string() + "': " + mk.message());
        }
        // The extension is not known per tile either; PNG tiles start with the
        // PNG signature, everything else is JPEG.
        const bool png = bytes.size() > 4 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G';
        const fs::path file = dir / (std::to_string(row) + (png ? ".png" : ".jpg"));
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out) {
            throw ProjectIOError("cannot write '" + file.string() + "'");
        }
    });
    if (options.write_metadata) {
        write_text(root / "scheme.json", scheme_json(info, options.tms_rows));
        if (options.tms_rows) {
            write_text(root / "tilemapresource.xml", tile_map_resource(info, options.title));
        }
    }
    return info;
}

}  // namespace alphashape
