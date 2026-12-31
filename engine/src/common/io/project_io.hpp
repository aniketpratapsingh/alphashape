#pragma once

// The on-disk project container.
//
// Layout:
//
//     myproject.psx              the project file (directory form)
//     myproject.files/           literal "{projectname}.files"
//         project.zip            doc.xml + binary entries
//         cache/                 scratch: undo spill, GeoTIFF codec files
//         lock                   present only while a writer holds the project
//
// .psx is a small text manifest pointing at the .files folder. That keeps the
// project openable by path, gives a format marker to sniff, and costs nothing.
//
// A path ending in .psz is the single-file form: one zip holding
// exactly the entries project.zip holds, so a .psz and a directory project
// carry the same document.
//
// With lazy loading enabled (ProjectIO::set_lazy_load; the CLI does), opening
// a project reads doc.xml and the small containers and leaves the heavy
// payloads in the archive; each is decoded the first time something reads it
// (see common/core/lazy_asset.hpp). Saving a project writes a payload that was
// never read by copying its stored bytes, so opening and re-saving a large
// project costs about what the unread payloads' compressed size costs to copy,
// not what decoding and encoding them costs.

#include <cstdint>
#include <memory>
#include <string>

#include "common/core/document.hpp"

namespace alphashape {

struct ReadReport;

struct ProjectIO {
    /// Save to `path`. A ".psz" path writes one archive; anything else writes
    /// the .psx manifest plus "name.files/project.zip". Both go through a temp
    /// file and rename, so a failed save never truncates the previous project.
    ///
    /// `absolute_paths` stores every path absolutely instead of relative to
    /// the project file, and records Project/AbsolutePaths="true". The key is
    /// absent for the default relative layout, so the directory form keeps the
    /// bytes it had before the key existed.
    static void save(const Document& document, const std::string& path,
                     bool absolute_paths = false);

    /// Load from a .psz archive, a .psx manifest, or directly from a
    /// project.zip. `report`, when non-null, receives non-fatal warnings
    /// (including photographs that could not be found).
    static std::shared_ptr<Document> load(const std::string& path,
                                          ReadReport* report = nullptr);

    /// The encoded size at which a single dense product (depth-map set, point
    /// cloud, mesh) is streamed through a scratch file instead of being built
    /// as one in-memory vector, on both save and load. Defaults to 256 MiB;
    /// zero forces the in-memory path for every product. Tests lower it to
    /// exercise the streaming path on a small product.
    static void set_stream_threshold(std::uint64_t bytes);
    static std::uint64_t stream_threshold();

    /// Whether load() leaves the heavy payloads (tie points, depth maps, dense
    /// clouds, meshes and their textures, DEMs, orthomosaics, tiled models) in
    /// the archive until something reads them. Off by default, because it
    /// changes two things a library caller may rely on: a damaged payload is
    /// reported when it is first read rather than by load(), and the project
    /// file must stay in place for as long as the Document is used. The CLI
    /// turns it on (a short-lived process whose project file persists); a
    /// library caller opts in with set_lazy_load(true) or the environment
    /// variable ALPHASHAPE_LAZY_LOAD=1. A loaded project is identical either
    /// way; only when the work happens differs.
    static void set_lazy_load(bool enabled);
    static bool lazy_load();
};

}  // namespace alphashape
