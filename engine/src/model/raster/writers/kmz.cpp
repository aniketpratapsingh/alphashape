#include "model/raster/writers/kmz.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "base/io/scratch_dir.hpp"
#include "base/io/xml_writer.hpp"
#include "base/io/zip.hpp"
#include "base/utils/error.hpp"
#include "image/io/codec.hpp"

namespace alphashape {
namespace {

using TileKey = std::array<int, 3>;  // z, x, y

std::string num(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), "%.9g", value);
    return buffer;
}

std::string tile_path(const TileKey& k) {
    return std::to_string(k[0]) + "/" + std::to_string(k[1]) + "/" + std::to_string(k[2]);
}

/// Everything the document builders need.
struct Builder {
    const PyramidInfo& info;
    const std::set<TileKey>& tiles;
    const std::string& ext;
    int folder_depth;

    bool exists(int z, int x, int y) const { return tiles.count(TileKey{z, x, y}) != 0; }

    std::vector<TileKey> children(const TileKey& k) const {
        std::vector<TileKey> out;
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                const TileKey c{k[0] + 1, k[1] * 2 + dx, k[2] * 2 + dy};
                if (exists(c[0], c[1], c[2])) {
                    out.push_back(c);
                }
            }
        }
        return out;
    }

    TileBounds lon_lat(const TileKey& k) const {
        return to_lon_lat(info.scheme, tile_bounds(info.scheme, k[0], k[1], k[2]));
    }

    void region(XmlWriter& xml, const TileKey& k, bool has_children, bool top_level) const {
        const TileBounds b = lon_lat(k);
        const int ts = info.scheme.tile_size;
        xml.open("Region");
        xml.open("LatLonAltBox");
        xml.element("north", num(b.max_y));
        xml.element("south", num(b.min_y));
        xml.element("east", num(b.max_x));
        xml.element("west", num(b.min_x));
        xml.close();
        xml.open("Lod");
        xml.element("minLodPixels", top_level ? "-1" : std::to_string(ts / 2));
        xml.element("maxLodPixels", has_children ? std::to_string(ts * 2) : "-1");
        xml.close();
        xml.close();
    }

    /// Emits the overlay of `k`, the inline descendants down to `remaining`
    /// levels and NetworkLinks to the rest. `from` is the directory of the
    /// document being written (to make the links relative); pending collects the
    /// tiles that need their own document.
    void tile(XmlWriter& xml, const TileKey& k, const TileKey& doc, int remaining,
              std::deque<TileKey>& pending, std::set<TileKey>& queued) const {
        const std::vector<TileKey> kids = children(k);
        const bool top = k[0] == info.min_zoom;
        xml.open("Folder");
        xml.element("name", tile_path(k));
        region(xml, k, !kids.empty(), top);
        const TileBounds b = lon_lat(k);
        xml.open("GroundOverlay");
        xml.element("name", tile_path(k));
        xml.element("drawOrder", std::to_string(k[0]));
        xml.open("Icon");
        xml.element("href", relative(doc, k, ext));
        xml.close();
        xml.open("LatLonBox");
        xml.element("north", num(b.max_y));
        xml.element("south", num(b.min_y));
        xml.element("east", num(b.max_x));
        xml.element("west", num(b.min_x));
        xml.close();
        xml.close();
        for (const TileKey& kid : kids) {
            if (remaining > 1) {
                tile(xml, kid, doc, remaining - 1, pending, queued);
            } else {
                network_link(xml, kid, doc);
                if (queued.insert(kid).second) {
                    pending.push_back(kid);
                }
            }
        }
        xml.close();
    }

    void network_link(XmlWriter& xml, const TileKey& kid, const TileKey& doc) const {
        const TileBounds b = lon_lat(kid);
        const int ts = info.scheme.tile_size;
        xml.open("NetworkLink");
        xml.element("name", tile_path(kid));
        xml.open("Region");
        xml.open("LatLonAltBox");
        xml.element("north", num(b.max_y));
        xml.element("south", num(b.min_y));
        xml.element("east", num(b.max_x));
        xml.element("west", num(b.min_x));
        xml.close();
        xml.open("Lod");
        xml.element("minLodPixels", std::to_string(ts / 2));
        xml.element("maxLodPixels", "-1");
        xml.close();
        xml.close();
        xml.open("Link");
        xml.element("href", relative(doc, kid, "kml"));
        xml.element("viewRefreshMode", "onRegion");
        xml.close();
        xml.close();
    }

    /// The path of `target` (+ extension) relative to the directory of the
    /// document written at `doc`'s location: documents sit at {z}/{x}/{y}.kml, so
    /// their directory is {z}/{x}/.
    static std::string relative(const TileKey& doc, const TileKey& target,
                                const std::string& extension) {
        (void)doc;
        return "../../" + tile_path(target) + "." + extension;
    }
};

}  // namespace

PyramidInfo write_kmz(const std::string& path, const PyramidProducer& produce,
                      const KmzOptions& options) {
    if (options.folder_depth < 1 || options.folder_depth > 16) {
        throw ValueError("KMZ: folder_depth must be 1..16");
    }
    // The encoded tiles go to scratch files as they arrive (only their keys stay
    // in memory), so the archive's size is not held in memory while the pyramid is
    // produced; they are read back one at a time into the zip.
    std::set<TileKey> tiles;
    ScratchDir scratch(std::filesystem::path{}, "kmz-tiles");
    const auto spill_path = [&scratch](const TileKey& k) {
        return scratch.file(std::to_string(k[0]) + "_" + std::to_string(k[1]) + "_" +
                            std::to_string(k[2]) + ".tile");
    };
    const PyramidInfo info = produce([&tiles, &spill_path](int z, int x, int y,
                                                           const std::vector<std::uint8_t>& bytes) {
        const TileKey key{z, x, y};
        std::ofstream out(spill_path(key), std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()),
                  static_cast<std::streamsize>(bytes.size()));
        out.close();
        if (!out) {
            throw ProjectIOError("KMZ: cannot write a scratch tile");
        }
        tiles.insert(key);
    });
    if (info.scheme.profile == TileProfile::Source) {
        throw ValueError("KMZ needs global_profile mercator or geodetic (KML is longitude/latitude)");
    }
    if (info.elevation) {
        throw ValueError("KMZ holds imagery; an elevation raster cannot be written as a super-overlay");
    }
    if (tiles.empty()) {
        throw ValueError("KMZ: the raster produced no tiles");
    }
    const std::string ext = tile_extension(info.format);
    const Builder builder{info, tiles, ext, options.folder_depth};

    // Documents: every tile at the lowest zoom, plus any tile whose parent was
    // not written (the alpha average can empty a parent of nearly-clear children).
    std::deque<TileKey> pending;
    std::set<TileKey> queued;
    for (const TileKey& k : tiles) {
        const bool orphan = k[0] == info.min_zoom ||
                            !builder.exists(k[0] - 1, k[1] / 2, k[2] / 2);
        if (orphan && queued.insert(k).second) {
            pending.push_back(k);
        }
    }
    const std::vector<TileKey> roots(pending.begin(), pending.end());

    ZipStreamWriter zip(path);
    {
        const TileBounds ll = to_lon_lat(info.scheme, info.data_bounds);
        const double lon = (ll.min_x + ll.max_x) / 2.0;
        const double lat = (ll.min_y + ll.max_y) / 2.0;
        const double extent_deg = std::max(ll.max_y - ll.min_y,
                                           (ll.max_x - ll.min_x) * std::cos(lat * 3.14159265358979 / 180.0));
        XmlWriter xml;
        xml.open("kml", {{"xmlns", "http://www.opengis.net/kml/2.2"}});
        xml.open("Document");
        xml.element("name", options.name);
        xml.open("LookAt");
        xml.element("longitude", num(lon));
        xml.element("latitude", num(lat));
        xml.element("range", num(std::max(extent_deg, 1e-4) * 111000.0 * 1.5));
        xml.close();
        for (const TileKey& k : roots) {
            const TileBounds b = builder.lon_lat(k);
            xml.open("NetworkLink");
            xml.element("name", tile_path(k));
            xml.open("Region");
            xml.open("LatLonAltBox");
            xml.element("north", num(b.max_y));
            xml.element("south", num(b.min_y));
            xml.element("east", num(b.max_x));
            xml.element("west", num(b.min_x));
            xml.close();
            xml.open("Lod");
            xml.element("minLodPixels", "-1");
            xml.element("maxLodPixels", "-1");
            xml.close();
            xml.close();
            xml.open("Link");
            xml.element("href", tile_path(k) + ".kml");
            xml.element("viewRefreshMode", "onRegion");
            xml.close();
            xml.close();
        }
        xml.close();
        xml.close();
        zip.add("doc.kml", xml.str());
    }

    // One document per chain start, breadth first; writing a document may queue
    // the tiles its NetworkLinks lead to.
    while (!pending.empty()) {
        const TileKey doc = pending.front();
        pending.pop_front();
        XmlWriter xml;
        xml.open("kml", {{"xmlns", "http://www.opengis.net/kml/2.2"}});
        xml.open("Document");
        xml.element("name", tile_path(doc));
        builder.tile(xml, doc, doc, options.folder_depth, pending, queued);
        xml.close();
        xml.close();
        zip.add(tile_path(doc) + ".kml", xml.str());
    }
    for (const TileKey& k : tiles) {
        zip.add(tile_path(k) + "." + ext, image_detail::read_file_bytes(spill_path(k).string()));
    }
    zip.finish();
    return info;
}

}  // namespace alphashape
