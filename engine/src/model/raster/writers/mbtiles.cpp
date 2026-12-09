#include "model/raster/writers/mbtiles.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "base/utils/error.hpp"
#include "model/raster/writers/geopackage.hpp"
#include "model/raster/writers/sqlite_db.hpp"

namespace alphashape {

#if defined(ALPHASHAPE_USE_SQLITE3)

namespace {

std::string number(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.8f", value);
    return buffer;
}

}  // namespace

PyramidInfo write_mbtiles(const std::string& path, const PyramidProducer& produce,
                          const MbtilesOptions& options) {
    SqliteDb db(path);
    db.exec("BEGIN");
    db.exec("CREATE TABLE metadata (name TEXT, value TEXT)");
    db.exec(
        "CREATE TABLE tiles (zoom_level INTEGER, tile_column INTEGER, tile_row INTEGER, "
        "tile_data BLOB)");
    db.exec("CREATE UNIQUE INDEX tile_index ON tiles (zoom_level, tile_column, tile_row)");

    // The profile is only known from the summary, after the tiles are in; the
    // check below then rejects a non-Mercator pyramid.
    SqliteDb::Statement insert(db,
                               "INSERT INTO tiles (zoom_level, tile_column, tile_row, tile_data) "
                               "VALUES (?1, ?2, ?3, ?4)");
    const PyramidInfo info = produce([&insert](int z, int x, int y,
                                               const std::vector<std::uint8_t>& bytes) {
        // MBTiles rows count from the bottom (TMS); a Mercator matrix is 2^z high.
        const std::int64_t rows = static_cast<std::int64_t>(1) << z;
        insert.bind(1, static_cast<std::int64_t>(z));
        insert.bind(2, static_cast<std::int64_t>(x));
        insert.bind(3, rows - 1 - static_cast<std::int64_t>(y));
        insert.bind_blob(4, bytes);
        insert.run();
    });
    if (info.scheme.profile != TileProfile::Mercator) {
        throw ValueError("MBTiles holds Web Mercator tiles only; use global_profile=mercator");
    }

    const TileBounds lonlat = to_lon_lat(info.scheme, info.data_bounds);
    const double west = std::clamp(lonlat.min_x, -180.0, 180.0);
    const double east = std::clamp(lonlat.max_x, -180.0, 180.0);
    const double south = std::clamp(lonlat.min_y, -85.0511287798, 85.0511287798);
    const double north = std::clamp(lonlat.max_y, -85.0511287798, 85.0511287798);
    SqliteDb::Statement meta(db, "INSERT INTO metadata (name, value) VALUES (?1, ?2)");
    const auto put = [&meta](const std::string& key, const std::string& value) {
        meta.bind(1, key);
        meta.bind(2, value);
        meta.run();
    };
    put("name", options.name);
    put("type", options.type);
    put("version", "1.0");
    put("description", options.description);
    put("format", info.format == TileFormat::Png ? "png" : "jpg");
    put("bounds", number(west) + "," + number(south) + "," + number(east) + "," + number(north));
    put("center", number((west + east) / 2.0) + "," + number((south + north) / 2.0) + "," +
                      std::to_string(info.max_zoom));
    put("minzoom", std::to_string(info.min_zoom));
    put("maxzoom", std::to_string(info.max_zoom));
    if (!options.attribution.empty()) {
        put("attribution", options.attribution);
    }
    if (info.elevation) {
        put("encoding", "terrain-rgb: height = -10000 + 0.1 * (R*65536 + G*256 + B)");
    }
    db.exec("COMMIT");
    return info;
}

#else  // !ALPHASHAPE_USE_SQLITE3

PyramidInfo write_mbtiles(const std::string&, const PyramidProducer&, const MbtilesOptions&) {
    throw Error("MBTiles export needs a build with SQLite3");
}

#endif

}  // namespace alphashape
