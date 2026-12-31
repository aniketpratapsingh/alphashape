#pragma once

// doc.xml: the document description stored inside project.zip.
//
// This header is the only public entry point; the implementation is split by
// format version (see common/io/doc_xml.cpp, which is the dispatcher):
//
//   doc_xml_common.{hpp,cpp}  the XML tree and parser, escaping, numeric and
//                             value formatting, calibration/meta/CRS helpers
//   sidecars.{hpp,cpp}        every magic-tagged binary codec and the container
//                             validators shared by both readers
//   doc_xml_v1.cpp            the v1 reader (flat entry names, one asset
//                             per kind, no multi-instance containers)
//   doc_xml_v2.cpp            the v2 writer and its reader
//
// WRITTEN FORMAT (v2). Root <document version="2" next_id active_id> with
// global_crs, meta and <chunks>/<chunk>. A chunk carries the full container set
// of §4.4 -- sensors, cameras, camera_groups, frames, markers (+marker_groups),
// scalebars, tie_points, mask_sets/masks, depth_map_sets/depth_maps,
// dense_clouds/dense_cloud, models/model (+texture/pages), tiled_models,
// elevations/elevation, orthomosaics/orthomosaic, trajectories/trajectory,
// shapes, panorama, region, transform, crs, meta -- and every asset of every
// kind, not just the active one. A container is written only when non-empty.
//
// Bulk data never goes into the XML. Each chunk's binary entries live under
// chunks/<chunk_id>/ (tie_points/, depth_maps/, point_clouds/, models/,
// elevations/, orthomosaics/, masks/, shapes.shp, trajectories/, frames.bin,
// tiled_models/). Every entry carries a four-byte magic and a version
// independent decoder, so v1 and v2 point at the same encodings through
// different paths. See sidecars.hpp for the layouts.
//
// READER. version == 1 loads through the v1 reader exactly as before;
// version 2, 3 or 4 loads through the v2 reader (which is strict about unknown
// elements inside <chunk>; v3 and v4 differ only in the depth-map sidecar
// encoding, ADM1 -> ADM2 -> ADM3, which the codec keys off its own magic); a
// missing version or one newer than Document::kFormatVersion raises
// ProjectIOError.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "base/io/lazy_source.hpp"
#include "base/io/zip.hpp"
#include "common/core/document.hpp"
#include "common/core/lazy_asset.hpp"

namespace alphashape {

/// Name of the XML entry inside project.zip.
inline constexpr const char* kDocXmlEntry = "doc.xml";

/// Side information collected while reading a project (§4.5).
///
/// `version` is the doc.xml format version that was read (0 when the archive
/// was rejected before the version could be determined). `warnings` are
/// non-fatal problems: unknown attributes, elements of a newer minor revision
/// the reader deliberately skipped, missing optional sidecars, and frames whose
/// recorded paths could not be resolved. Warnings never abort loading; every
/// condition that does abort loading raises ProjectIOError.
struct ReadReport {
    int version = 0;
    std::vector<std::string> warnings;
};

/// Where a project container lives, for the reader/writer that needs it.
///
/// `project_dir` is the directory holding the project file; frame paths are
/// stored relative to it and resolved against it (see common/io/paths.hpp). An
/// empty project_dir leaves paths exactly as the model holds them, which is
/// what an in-memory archive (tests, imports) expects.
///
/// `scratch_dir` is used by the file-based codecs (the GeoTIFF sidecars) before
/// falling back to the platform temporary directory.
struct IoContext {
    std::string project_dir;
    std::string scratch_dir;
    /// Store frame paths as absolute even when a relative form is possible.
    bool absolute_paths = false;
    /// A dense product (depth-map set, point cloud, mesh) whose encoded size
    /// reaches this many bytes is written to a scratch file and streamed into
    /// the archive instead of being encoded to one in-memory vector. Below it
    /// the product takes the in-memory path, so a small project's bytes and
    /// peak memory are unchanged. Zero disables streaming (always in memory).
    std::uint64_t stream_threshold = std::uint64_t(256) << 20;  // 256 MiB
    /// Reading: when set, the archive being read is a file that outlives the
    /// read, and the heavy payloads (tie points, depth maps, clouds, meshes,
    /// DEMs, orthomosaics, tiled models) are left in it and decoded on first
    /// access instead of being decoded now. Null decodes everything eagerly,
    /// which is what an in-memory archive needs.
    std::shared_ptr<LazySource> lazy_source;
    /// Writing: when set, receives every payload the writer carried over from
    /// its source archive, so the caller can re-point it once the new archive is
    /// in place.
    std::shared_ptr<LazyRebindLog> rebind_log;
};

/// Write doc.xml and every binary sidecar into `sink`.
///
/// `sink` is either an in-memory ZipArchive (tests, existing callers) or a
/// ZipStreamWriter that streams each entry straight to disk. The document
/// writer only ever sees the ZipSink interface, so the same code produces both.
///
/// Only the current format (Document::kFormatVersion, v4) can be written; a
/// different `version` raises ProjectIOError rather than silently upgrading.
/// Throws ProjectIOError for content the format cannot represent, rather than
/// silently dropping it.
void write_document(const Document& document, ZipSink& sink,
                    int version = Document::kFormatVersion,
                    const IoContext& context = IoContext{});

/// Rebuild a Document from an archive written by write_document.
///
/// `source` is either an in-memory ZipArchive or a lazy ZipFileReader. When
/// `report` is non-null it receives the format version that was read and any
/// non-fatal warnings. When `context.project_dir` is set, relative frame paths
/// are resolved against it and a missing photo is a warning, not an error.
/// Throws ProjectIOError on malformed or unsupported input.
std::shared_ptr<Document> read_document(const ZipSource& source,
                                        ReadReport* report = nullptr,
                                        const IoContext& context = IoContext{});

}  // namespace alphashape
