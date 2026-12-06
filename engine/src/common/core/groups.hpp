#pragma once

// Grouping containers (WP-11.1, M11 §4.3). Markers, point clouds and models are
// grouped by a plain labelled group; cameras use a richer group that records
// how Metashape would have created it (folder import, station, fixed rig).

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace alphashape {

namespace group_tags {
struct MarkerTag;
struct PointCloudTag;
struct ModelTag;
}  // namespace group_tags

/// A labelled set of members of one kind. `members` holds the ids of the
/// grouped objects; they are kept ascending and unique.
template <class Tag>
struct Group {
    std::int32_t id = -1;
    std::string label;
    std::vector<std::int32_t> members;

    bool operator==(const Group&) const = default;
};

using MarkerGroup = Group<group_tags::MarkerTag>;
using PointCloudGroup = Group<group_tags::PointCloudTag>;
using ModelGroup = Group<group_tags::ModelTag>;

/// How a camera group came into existence. `None` is a plain user group;
/// `Folder` records the import folder in `folder`; `Station` groups cameras
/// that share a camera station; `Fixed` groups a rigid multi-camera rig.
enum class CameraGroupType { None, Folder, Station, Fixed };

/// The stored rigid offset of one rig member relative to the group's master
/// camera (the first member): X_member = R X_master + t, with X_master in the
/// master's camera frame. `rotation` is R row-major.
struct RigOffset {
    std::int32_t camera_id = -1;
    std::array<double, 9> rotation = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    std::array<double, 3> translation = {0, 0, 0};

    bool operator==(const RigOffset&) const = default;
};

/// A camera group. Unlike `Group<Tag>` this carries the group type and, for
/// `CameraGroupType::Folder`, the source folder path.
struct CameraGroup {
    std::int32_t id = -1;
    std::string label;
    std::vector<std::int32_t> members;
    CameraGroupType type = CameraGroupType::None;
    std::string folder;
    /// Rig offsets of the members other than the master, for a `Fixed` group.
    /// Empty means "take the offsets from the poses at the start of the solve".
    std::vector<RigOffset> rig;

    bool operator==(const CameraGroup&) const = default;
};

/// A connected set of cameras the alignment kept apart from the main block.
/// AlignCameras (hierarchical mode) records one per camera set it could solve
/// but could not tie to the rest through shared tracks. `camera_ids` is sorted
/// ascending. `placed` is true for the component whose poses were written to the
/// chunk's cameras; the others stay unaligned until they are merged.
struct Component {
    std::int32_t id = -1;
    std::string label;
    std::vector<std::int32_t> camera_ids;
    bool placed = false;

    bool operator==(const Component&) const = default;
};

}  // namespace alphashape
