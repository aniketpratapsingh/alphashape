#pragma once

// Out-of-core TV-L1 surface extraction.
//
// The in-memory pipeline (tv_fusion.hpp, then extract_isosurface) holds the whole
// lattice. This module runs the same stages over an OutOfCoreVolume:
//
//   1. accumulate the per-voxel depth histograms brick by brick
//      (brick_histogram.hpp),
//   2. initialise the field (the weighted median where a voxel was measured,
//      propagated brick by brick to the voxels that were not; see
//      fill_unmeasured_field),
//   3. run the streaming primal-dual sweeps (volume_sweep.hpp),
//   4. extract the iso-surface brick by brick with the same marching-tetrahedra
//      routine the in-memory path uses, and
//   5. decimate: on the whole mesh when it fits the memory budget, otherwise
//      brick by brick with the vertices shared between bricks pinned.
//
// Extraction. A brick owns the cubes whose lowest corner lies inside it, so the
// corner block it reads is the brick plus one voxel layer from its positive
// neighbours. Block positions are computed in lattice units from integer
// origins, so a vertex that two bricks both produce has bit-identical
// coordinates in both. A vertex is identified across bricks by the exact pair of
// global lattice corner indices of the grid edge it sits on (an integer key, not
// a quantised position); vertices that fall exactly on a lattice corner are
// identified by that corner. Vertex ids follow first appearance in brick order
// (z, then y, then x), so the output does not depend on thread scheduling.
//
// Masking. As in the in-memory path, a cube contributes only when all eight
// corners are "observed": within `mask_radius` voxels (6-neighbourhood steps) of
// a voxel that received a depth sample. The observed set is computed per brick
// from the histogram words, with the halo that radius needs.
//
// Differences from the in-memory path are listed in LIMITATIONS.md: the sweeps
// treat an inactive brick as the lattice boundary, and the nearest-measurement
// initial field is propagated per brick rather than over the whole lattice.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "common/algorithm/mesh/brick_histogram.hpp"
#include "common/algorithm/mesh/out_of_core_volume.hpp"
#include "common/algorithm/mesh/volume_sweep.hpp"
#include "common/algorithm/stereo/depth_map_reader.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/checkpoint.hpp"
#include "common/tasks/task.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::meshing {

/// Give every unmeasured voxel of the active bricks of a sweep volume the value
/// of its nearest measured voxel. Measured voxels hold the weighted median of
/// their histogram; `volume` must come from make_sweep_volume with a NaN
/// `unmeasured` value, which marks the voxels to fill. The propagation is a
/// breadth-first search inside each brick (seeded by the brick's own measured
/// voxels and by the filled voxels of face-adjacent bricks), repeated over the
/// bricks until nothing changes. A voxel no measurement reaches (an active brick
/// cut off from every measurement) becomes +1, free space. u-bar follows u.
void fill_unmeasured_field(OutOfCoreVolume& volume, int level, const Progress& progress = {});

struct OocMeshOptions {
    /// Voxels (6-neighbourhood dilation steps) around a measured voxel that count
    /// as observed; -1 disables the mask. The in-memory path observes the
    /// measured set dilated once ("disabled" interpolation), five times
    /// ("enabled") or not at all ("extrapolated").
    int mask_radius = 1;
};

struct OocMeshStats {
    std::size_t bricks = 0;               ///< active bricks visited
    std::size_t bricks_with_surface = 0;  ///< bricks that produced at least one face
    std::size_t vertices = 0;             ///< vertices after cross-brick merging
    std::size_t faces = 0;
    std::size_t shared_vertices = 0;      ///< vertices a second brick looked up and reused
    bool per_brick_decimation = false;    ///< the last finish used the per-brick path
    std::size_t final_faces = 0;
};

/// The raw surface of a solved volume: the merged mesh, and where each brick's
/// faces sit in it.
struct OocSurface {
    Mesh mesh;
    /// One entry per visited brick: the face count after that brick, so brick i
    /// owns faces [end[i-1], end[i]).
    std::vector<std::size_t> brick_face_end;
    OocMeshStats stats;
};

/// Extract the iso-surface (the volume's iso, 0 by default) of the solver field
/// u of `level`. The volume must hold solver state (HistogramTv or
/// HistogramTgv). Throws ValueError for another layout, CancelledError when
/// `progress` requests a stop.
OocSurface extract_out_of_core_surface(const OutOfCoreVolume& volume, int level,
                                       const OocMeshOptions& options,
                                       const Progress& progress = {});

struct OocFinishOptions {
    /// Components smaller than this fraction of the largest are dropped (0 off).
    double small_component_fraction = 0.01;
    bool preserve_boundary = true;
    /// A mesh with more faces than this is decimated brick by brick.
    std::size_t whole_mesh_max_faces = 2000000;
    /// Memory the decimation may use; 0 = unlimited. The whole-mesh path needs
    /// about estimated_decimation_bytes(faces).
    std::uint64_t memory_bytes = 0;
    /// Always decimate brick by brick (tests, and callers that know better).
    bool force_per_brick = false;
};

/// Working set of quadric decimation per face (bytes), as used by
/// whole_mesh_decimation_fits.
std::uint64_t estimated_decimation_bytes(std::size_t faces);

/// True when the whole mesh may be decimated in one piece.
bool whole_mesh_decimation_fits(std::size_t faces, const OocFinishOptions& options);

/// Clean up and decimate an extracted surface. `target_of` maps the face count
/// (after small-component removal on the whole-mesh path, before it on the
/// per-brick path) to the target; a target at or above the count means no
/// decimation. The whole-mesh path is exactly the in-memory sequence: remove
/// small components, decimate with the existing quadric code, drop unreferenced
/// vertices. The per-brick path decimates each brick's faces as a separate mesh
/// with every vertex shared with another brick pinned (so seams stay identical
/// on both sides and the surface stays watertight), then removes small
/// components. Per-brick targets are proportional to the brick's face count, and
/// pinned vertices cannot collapse, so the result may stay above a small target.
/// `stats`, when given, receives the extraction counts plus which path ran.
Mesh finish_out_of_core_surface(OocSurface surface,
                                const std::function<std::size_t(std::size_t)>& target_of,
                                const OocFinishOptions& options = {},
                                OocMeshStats* stats = nullptr);

/// Receives the start and end of each phase of fuse_out_of_core ("histogram",
/// "initialise", "sweeps", "extract"); tests use it to sample memory per phase.
struct OocPhaseObserver {
    std::function<void(const std::string&)> begin;
    std::function<void(const std::string&)> end;
};

struct OocFusionOptions {
    /// Voxels along the longest bounding-box axis.
    int resolution = 128;
    /// Brick edge in voxels; 0 picks 32, 16 or 8 so that a sweep slab fits the budget.
    int brick = 0;
    /// As TvFusionOptions.
    double truncation_voxels = 3.0;
    double front_band = 3.0;
    int pixel_step = 1;
    double lambda = 1.0;
    int iterations = 300;
    int mask_radius = 1;
    SweepOptions sweep;
    /// Where the scratch bricks go (empty: the system temporary directory).
    std::filesystem::path project_path;
    /// Resume support. When `checkpoint` is set, the run is resumable at phase
    /// granularity: the histogram volume and the solver-state volume live in
    /// `histogram/` and `state/` under `resume_root` (a directory the checkpoint
    /// owns) and stay there, with the checkpoint recording which phases finished
    /// and how many sweeps ran, until the surface is extracted. A later call with
    /// a checkpoint that loaded the same progress skips the finished phases and
    /// continues the sweeps from the last recorded block. The sweeps run in blocks
    /// of `kSweepBlock` iterations; a block interrupted by a crash (not by a
    /// cancel, which stops between sweeps) leaves the state inconsistent, and the
    /// run then restarts the sweeps from the persisted histogram. On success the
    /// two volumes are removed. Null (the default) keeps the run as it was.
    Checkpoint* checkpoint = nullptr;
    std::filesystem::path resume_root;
};

/// Sweeps between two checkpoint writes of a resumable run.
constexpr int kSweepBlock = 32;

/// The whole out-of-core TV-L1 pipeline from depth maps to a raw surface. The
/// depth maps are read through `reader` one camera at a time, so a store-backed
/// set is never held whole. Throws ValueError for invalid inputs,
/// CancelledError on a cancel request, core::BudgetError when the budget cannot
/// hold even the brick cache. The volumes run on three quarters of `budget` (reserved from
/// it for the call), leaving the rest for the caller's own data.
OocSurface fuse_out_of_core(const DepthMapReader& reader, const std::vector<BrickCamera>& cameras,
                            const Eigen::Vector3d& bbox_min, const Eigen::Vector3d& bbox_max,
                            const OocFusionOptions& options, core::MemoryBudget& budget,
                            const Progress& progress = {},
                            const OocPhaseObserver* observer = nullptr);

}  // namespace alphashape::meshing
