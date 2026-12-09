#include "model/raster/writers/geopackage.hpp"

#include <cctype>
#include <string>

#include "base/utils/error.hpp"
#include "model/raster/writers/sqlite_db.hpp"

namespace alphashape {

#if defined(ALPHASHAPE_USE_SQLITE3)

namespace {

constexpr std::int64_t kGpkgApplicationId = 1196444487;  // "GPKG"
constexpr std::int64_t kGpkgUserVersion = 10300;         // 1.3.0

const char* const kWgs84Wkt =
    "GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\",SPHEROID[\"WGS 84\",6378137,298.257223563,"
    "AUTHORITY[\"EPSG\",\"7030\"]],AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,"
    "AUTHORITY[\"EPSG\",\"8901\"]],UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\","
    "\"9122\"]],AUTHORITY[\"EPSG\",\"4326\"]]";

const char* const kPseudoMercatorWkt =
    "PROJCS[\"WGS 84 / Pseudo-Mercator\",GEOGCS[\"WGS 84\",DATUM[\"WGS_1984\","
    "SPHEROID[\"WGS 84\",6378137,298.257223563,AUTHORITY[\"EPSG\",\"7030\"]],"
    "AUTHORITY[\"EPSG\",\"6326\"]],PRIMEM[\"Greenwich\",0,AUTHORITY[\"EPSG\",\"8901\"]],"
    "UNIT[\"degree\",0.0174532925199433,AUTHORITY[\"EPSG\",\"9122\"]],AUTHORITY[\"EPSG\","
    "\"4326\"]],PROJECTION[\"Mercator_1SP\"],PARAMETER[\"central_meridian\",0],"
    "PARAMETER[\"scale_factor\",1],PARAMETER[\"false_easting\",0],"
    "PARAMETER[\"false_northing\",0],UNIT[\"metre\",1,AUTHORITY[\"EPSG\",\"9001\"]],"
    "AXIS[\"X\",EAST],AXIS[\"Y\",NORTH],AUTHORITY[\"EPSG\",\"3857\"]]";

/// A table name usable unquoted in SQL: letters, digits and underscore, not
/// starting with a digit (GeoPackage requires this for tile tables).
bool valid_table_name(const std::string& name) {
    if (name.empty() || std::isdigit(static_cast<unsigned char>(name[0])) != 0) {
        return false;
    }
    for (const char c : name) {
        if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '_') {
            return false;
        }
    }
    return name.rfind("gpkg", 0) != 0 && name.rfind("sqlite_", 0) != 0;
}

}  // namespace

bool sqlite_tile_writers_available() { return true; }

PyramidInfo write_geopackage(const std::string& path, const PyramidProducer& produce,
                             const GeoPackageOptions& options) {
    if (!valid_table_name(options.table_name)) {
        throw ValueError("GeoPackage: '" + options.table_name +
                         "' is not a valid tile table name (letters, digits and '_', not "
                         "starting with a digit or 'gpkg')");
    }
    const std::string table = options.table_name;
    SqliteDb db(path);
    db.exec("PRAGMA application_id = " + std::to_string(kGpkgApplicationId));
    db.exec("PRAGMA user_version = " + std::to_string(kGpkgUserVersion));
    db.exec("BEGIN");
    db.exec(
        "CREATE TABLE gpkg_spatial_ref_sys (srs_name TEXT NOT NULL, srs_id INTEGER PRIMARY KEY, "
        "organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL, "
        "definition TEXT NOT NULL, description TEXT)");
    db.exec(
        "CREATE TABLE gpkg_contents (table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT "
        "NULL, identifier TEXT UNIQUE, description TEXT DEFAULT '', last_change DATETIME NOT "
        "NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), min_x DOUBLE, min_y DOUBLE, "
        "max_x DOUBLE, max_y DOUBLE, srs_id INTEGER, CONSTRAINT fk_gc_r_srs_id FOREIGN KEY "
        "(srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id))");
    db.exec(
        "CREATE TABLE gpkg_tile_matrix_set (table_name TEXT NOT NULL PRIMARY KEY, srs_id "
        "INTEGER NOT NULL, min_x DOUBLE NOT NULL, min_y DOUBLE NOT NULL, max_x DOUBLE NOT "
        "NULL, max_y DOUBLE NOT NULL, CONSTRAINT fk_gtms_table_name FOREIGN KEY (table_name) "
        "REFERENCES gpkg_contents(table_name), CONSTRAINT fk_gtms_srs FOREIGN KEY (srs_id) "
        "REFERENCES gpkg_spatial_ref_sys(srs_id))");
    db.exec(
        "CREATE TABLE gpkg_tile_matrix (table_name TEXT NOT NULL, zoom_level INTEGER NOT NULL, "
        "matrix_width INTEGER NOT NULL, matrix_height INTEGER NOT NULL, tile_width INTEGER NOT "
        "NULL, tile_height INTEGER NOT NULL, pixel_x_size DOUBLE NOT NULL, pixel_y_size DOUBLE "
        "NOT NULL, CONSTRAINT pk_ttm PRIMARY KEY (table_name, zoom_level), CONSTRAINT "
        "fk_tmm_table_name FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name))");
    db.exec("CREATE TABLE " + table +
            " (id INTEGER PRIMARY KEY AUTOINCREMENT, zoom_level INTEGER NOT NULL, tile_column "
            "INTEGER NOT NULL, tile_row INTEGER NOT NULL, tile_data BLOB NOT NULL, UNIQUE "
            "(zoom_level, tile_column, tile_row))");

    // The three rows every GeoPackage must carry.
    {
        SqliteDb::Statement srs(db,
                                "INSERT INTO gpkg_spatial_ref_sys (srs_name, srs_id, organization, "
                                "organization_coordsys_id, definition, description) VALUES "
                                "(?1, ?2, ?3, ?4, ?5, ?6)");
        const auto add = [&srs](const std::string& name, std::int64_t id, const std::string& org,
                                const std::string& definition, const std::string& note) {
            srs.bind(1, name);
            srs.bind(2, id);
            srs.bind(3, org);
            srs.bind(4, id);
            srs.bind(5, definition);
            srs.bind(6, note);
            srs.run();
        };
        add("Undefined Cartesian SRS", -1, "NONE", "undefined", "undefined Cartesian coordinate "
            "reference system");
        add("Undefined Geographic SRS", 0, "NONE", "undefined",
            "undefined geographic coordinate reference system");
        add("WGS 84 geodetic", 4326, "EPSG", kWgs84Wkt, "longitude/latitude on WGS 84");
    }

    SqliteDb::Statement insert(db, "INSERT INTO " + table +
                                       " (zoom_level, tile_column, tile_row, tile_data) VALUES "
                                       "(?1, ?2, ?3, ?4)");
    const PyramidInfo info = produce([&insert](int z, int x, int y,
                                               const std::vector<std::uint8_t>& bytes) {
        insert.bind(1, static_cast<std::int64_t>(z));
        insert.bind(2, static_cast<std::int64_t>(x));
        insert.bind(3, static_cast<std::int64_t>(y));
        insert.bind_blob(4, bytes);
        insert.run();
    });

    const TileScheme& scheme = info.scheme;
    const std::int64_t srs_id = scheme.epsg == 0 ? -1 : scheme.epsg;
    if (srs_id != 4326) {
        std::string definition = options.srs_wkt.empty() ? "undefined" : options.srs_wkt;
        std::string name = "Source CRS";
        if (scheme.profile == TileProfile::Mercator) {
            definition = kPseudoMercatorWkt;
            name = "WGS 84 / Pseudo-Mercator";
        } else if (srs_id == -1) {
            definition = "undefined";
            name = "Local frame";
        }
        if (srs_id != -1) {
            SqliteDb::Statement srs(db,
                                    "INSERT INTO gpkg_spatial_ref_sys (srs_name, srs_id, "
                                    "organization, organization_coordsys_id, definition) VALUES "
                                    "(?1, ?2, 'EPSG', ?2, ?3)");
            srs.bind(1, name);
            srs.bind(2, srs_id);
            srs.bind(3, definition);
            srs.run();
        }
    }

    {
        SqliteDb::Statement contents(
            db,
            "INSERT INTO gpkg_contents (table_name, data_type, identifier, description, min_x, "
            "min_y, max_x, max_y, srs_id) VALUES (?1, 'tiles', ?2, ?3, ?4, ?5, ?6, ?7, ?8)");
        contents.bind(1, table);
        contents.bind(2, options.identifier.empty() ? table : options.identifier);
        contents.bind(3, options.description);
        contents.bind(4, info.data_bounds.min_x);
        contents.bind(5, info.data_bounds.min_y);
        contents.bind(6, info.data_bounds.max_x);
        contents.bind(7, info.data_bounds.max_y);
        contents.bind(8, srs_id);
        contents.run();
    }
    {
        SqliteDb::Statement set(db,
                                "INSERT INTO gpkg_tile_matrix_set (table_name, srs_id, min_x, "
                                "min_y, max_x, max_y) VALUES (?1, ?2, ?3, ?4, ?5, ?6)");
        set.bind(1, table);
        set.bind(2, srs_id);
        set.bind(3, scheme.origin_x);
        set.bind(4, scheme.origin_y - static_cast<double>(scheme.matrix_height0) * scheme.span0);
        set.bind(5, scheme.origin_x + static_cast<double>(scheme.matrix_width0) * scheme.span0);
        set.bind(6, scheme.origin_y);
        set.run();
    }
    {
        SqliteDb::Statement matrix(
            db,
            "INSERT INTO gpkg_tile_matrix (table_name, zoom_level, matrix_width, matrix_height, "
            "tile_width, tile_height, pixel_x_size, pixel_y_size) VALUES (?1, ?2, ?3, ?4, ?5, "
            "?6, ?7, ?8)");
        for (const ZoomInfo& zoom : info.zooms) {
            matrix.bind(1, table);
            matrix.bind(2, static_cast<std::int64_t>(zoom.z));
            matrix.bind(3, scheme.matrix_width(zoom.z));
            matrix.bind(4, scheme.matrix_height(zoom.z));
            matrix.bind(5, static_cast<std::int64_t>(scheme.tile_size));
            matrix.bind(6, static_cast<std::int64_t>(scheme.tile_size));
            matrix.bind(7, scheme.pixel_size(zoom.z));
            matrix.bind(8, scheme.pixel_size(zoom.z));
            matrix.run();
        }
    }
    db.exec("COMMIT");
    return info;
}

#else  // !ALPHASHAPE_USE_SQLITE3

bool sqlite_tile_writers_available() { return false; }

PyramidInfo write_geopackage(const std::string&, const PyramidProducer&,
                             const GeoPackageOptions&) {
    throw Error("GeoPackage export needs a build with SQLite3");
}

#endif

}  // namespace alphashape
