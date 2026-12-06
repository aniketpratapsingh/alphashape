#pragma once

// CameraGroupDialog: the properties of one camera group, chiefly its rig flag.
//
// A group of type CameraGroupType::Fixed is a rigid multi-camera rig: Optimize Cameras with
// fit_rig ties its members together with rig constraints. The dialog toggles that type. A group
// of another type becomes Fixed when the box is ticked and a plain group (None) when it is
// cleared; a folder or station group loses that tag when made a rig, so the dialog says so.

#include <cstddef>
#include <cstdint>
#include <string>

#include <QDialog>

#include "common/core/chunk.hpp"

class QCheckBox;
class QLabel;

namespace alphashape::gui {

/// Set or clear the rig flag of group `group_id` of `chunk`. Returns false when the group does
/// not exist; a group that is already in the requested state is left untouched (true).
bool set_camera_group_rig(Chunk& chunk, std::int32_t group_id, bool rig);

/// True when the group exists and is a rig.
bool camera_group_is_rig(const Chunk& chunk, std::int32_t group_id);

class CameraGroupDialog : public QDialog {
    Q_OBJECT

public:
    CameraGroupDialog(const std::string& label, std::size_t member_count, CameraGroupType type,
                      QWidget* parent = nullptr);

    QCheckBox* rig_checkbox() const { return rig_checkbox_; }
    QLabel* note_label() const { return note_label_; }
    bool rig() const;

private:
    QCheckBox* rig_checkbox_ = nullptr;
    QLabel* note_label_ = nullptr;
};

}  // namespace alphashape::gui
