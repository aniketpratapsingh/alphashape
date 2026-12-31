#pragma once

// Document and Workspace: the top of the model hierarchy.
//
//   Document -> Workspace -> Chunk -> Frame
//
// doc.xml root carries `document` with `chunks`, `global_crs`, `meta`,
// `settings`, `next_id`, `active_id`. The Workspace level is thin
// in v0 — it exists because the model has it and because chunks are the unit
// the task layer operates on.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/core/chunk.hpp"

namespace alphashape {

/// Groups chunks. One workspace in the common case; the level is cheap to
/// carry from the start.
class Workspace {
public:
    std::int32_t id() const { return id_; }
    void set_id(std::int32_t id) { id_ = id; }

    std::vector<std::shared_ptr<Chunk>>& chunks() { return chunks_; }
    const std::vector<std::shared_ptr<Chunk>>& chunks() const { return chunks_; }

    Chunk* find_chunk(std::int32_t id);
    const Chunk* find_chunk(std::int32_t id) const;

    /// Allocate the next chunk id and append a chunk.
    Chunk& add_chunk(std::string label);

    /// Append a chunk with a known id (used when loading a project). Keeps the
    /// id counter ahead of every id seen, so later add_chunk() never collides.
    Chunk& restore_chunk(std::int32_t id, std::string label);

    std::int32_t next_chunk_id() const { return next_chunk_id_; }
    void set_next_chunk_id(std::int32_t id) { next_chunk_id_ = id; }

    Meta& meta() { return meta_; }
    const Meta& meta() const { return meta_; }

private:
    std::int32_t id_ = 0;
    std::int32_t next_chunk_id_ = 0;
    std::vector<std::shared_ptr<Chunk>> chunks_;
    Meta meta_;
};

class DocumentCacheGuard;

/// The scratch directory for a project container path: `<base>.files/cache`,
/// or "" for an empty path. Shared by Document and ProjectIO so both agree,
/// including for a `<base>.files/project.zip` opened directly.
std::string project_cache_directory(const std::string& project_path);

/// The whole project. Owns workspaces and the next-id counters that keep
/// identities stable across save/load — matching the observed `next_id` /
/// `active_id` root attributes.
class Document {
public:
    Document();
    explicit Document(std::string path);

    /// Path the document was loaded from, or will be saved to. Empty for a
    /// new in-memory document.
    const std::string& path() const { return path_; }
    void set_path(std::string path);

    /// Scratch directory for this project, `<base>.files/cache`, or "" when the
    /// document has no on-disk location yet. Derived from path(),
    /// never stored in doc.xml. The directory is not created here; callers that
    /// write into it create it. It is removed when the last Document sharing
    /// this project's path is destroyed.
    std::string cache_dir() const;

    /// Keep the cache directory current at this moment alive after set_path()
    /// moves the document elsewhere. Save As uses it so undo spill files in the
    /// old cache stay readable until the history that references them is gone.
    /// Drop the returned token to release it.
    std::shared_ptr<void> pin_cache_directory() const;

    std::vector<std::shared_ptr<Workspace>>& workspaces() { return workspaces_; }
    const std::vector<std::shared_ptr<Workspace>>& workspaces() const {
        return workspaces_;
    }

    Workspace& workspace() { return *workspaces_.front(); }
    const Workspace& workspace() const { return *workspaces_.front(); }

    /// The active chunk, matching the observed `active_id` root attribute.
    std::int32_t active_chunk_id() const { return active_chunk_id_; }
    void set_active_chunk_id(std::int32_t id) { active_chunk_id_ = id; }

    Chunk* active_chunk();
    /// The same chunk for a document held through the shared read lock (the GUI's normal way in).
    const Chunk* active_chunk() const;

    /// Write this document to `path` with only the chunks named in `chunk_ids`
    /// (empty = every chunk). Chunk ids, their chunk-local id counters and
    /// `next_chunk_id()` are written unchanged, so the file can be appended to
    /// another project without an id collision. Throws
    /// ValueError for an id the document does not hold. Defined in
    /// common/io/project_io.cpp next to the writer it wraps.
    /// `absolute_paths` stores frame paths absolutely instead of relative to
    /// the project file.
    void save(const std::string& path,
              const std::vector<std::int32_t>& chunk_ids = {},
              bool absolute_paths = false) const;

    /// Document-level CRS used for display and export defaults.
    crs::CoordinateSystem global_coordinate_system() const;
    void set_global_coordinate_system(const crs::CoordinateSystem& cs);

    /// Project-format DTO; see Chunk::crs(). Deprecated.
    CRS& global_crs() { return global_crs_; }
    const CRS& global_crs() const { return global_crs_; }

    Meta& meta() { return meta_; }
    const Meta& meta() const { return meta_; }

    /// How many modifying operations have run against this document. A front
    /// end that saves after a command compares it before and after: unchanged
    /// means nothing needs writing. run_task() bumps it for every task that is
    /// not read_only(); code that edits a document by other means calls
    /// mark_modified().
    std::uint64_t revision() const { return revision_; }
    void mark_modified() { ++revision_; }

    /// Format version written into doc.xml. Bumping this is how a future
    /// reader detects an older file. Version 2 is the multi-instance layout (every
    /// container, all assets, per-chunk archive paths); version 1 files are
    /// still read exactly as before (see common/io/doc_xml.cpp).
    ///
    /// Version 3 (depth-map persistence) changed the depth-map sidecar from
    /// ADM1 to ADM2, which adds a per-map alignment fingerprint and filter
    /// mode. The XML vocabulary is otherwise v2's, and a v3 reader reads a v2
    /// project unchanged (its depth maps decode from ADM1). The version is
    /// still bumped so an OLDER build given a v3 project fails with the clear
    /// "newer than this build supports" message rather than the opaque
    /// "depth map file: bad header" its ADM2-less decoder would produce.
    ///
    /// Version 4 (repair provenance) moved the depth-map sidecar from ADM2 to
    /// ADM3, which adds an optional per-pixel provenance byte (repaired vs
    /// measured). A reader given a v3 project decodes ADM2 unchanged and every
    /// pixel reads as measured. As with v3, the version is bumped only so an
    /// older build fails with "newer than this build supports" rather than the
    /// opaque header error; the XML vocabulary is v2's.
    static constexpr int kFormatVersion = 4;

private:
    void refresh_cache_guard();

    std::string path_;
    mutable std::shared_ptr<DocumentCacheGuard> cache_guard_;
    std::vector<std::shared_ptr<Workspace>> workspaces_;
    std::int32_t active_chunk_id_ = -1;
    CRS global_crs_;
    Meta meta_;
    std::uint64_t revision_ = 0;
};

}  // namespace alphashape
