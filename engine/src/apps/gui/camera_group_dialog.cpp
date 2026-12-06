#include "apps/gui/camera_group_dialog.hpp"

#include <QCheckBox>
#include <QDialogButtonBox>
#include <QLabel>
#include <QString>
#include <QVBoxLayout>

namespace alphashape::gui {

bool set_camera_group_rig(Chunk& chunk, std::int32_t group_id, bool rig) {
    for (CameraGroup& group : chunk.camera_groups()) {
        if (group.id != group_id) {
            continue;
        }
        const bool is_rig = group.type == CameraGroupType::Fixed;
        if (is_rig != rig) {
            group.type = rig ? CameraGroupType::Fixed : CameraGroupType::None;
        }
        return true;
    }
    return false;
}

bool camera_group_is_rig(const Chunk& chunk, std::int32_t group_id) {
    for (const CameraGroup& group : chunk.camera_groups()) {
        if (group.id == group_id) {
            return group.type == CameraGroupType::Fixed;
        }
    }
    return false;
}

CameraGroupDialog::CameraGroupDialog(const std::string& label, std::size_t member_count,
                                     CameraGroupType type, QWidget* parent)
    : QDialog(parent) {
    setObjectName(QStringLiteral("dialog.camera_group"));
    setWindowTitle(tr("Camera Group"));
    auto* root = new QVBoxLayout(this);
    root->addWidget(new QLabel(tr("%1 (%2 camera(s))")
                                   .arg(QString::fromStdString(label))
                                   .arg(static_cast<qulonglong>(member_count)),
                               this));
    rig_checkbox_ = new QCheckBox(tr("Treat as a fixed rig"), this);
    rig_checkbox_->setObjectName(QStringLiteral("cameragroup.rig"));
    rig_checkbox_->setToolTip(tr("Optimize Cameras with \"Fit rig\" keeps the members of a rig at "
                                 "fixed relative poses."));
    rig_checkbox_->setChecked(type == CameraGroupType::Fixed);
    root->addWidget(rig_checkbox_);
    note_label_ = new QLabel(this);
    note_label_->setObjectName(QStringLiteral("cameragroup.note"));
    note_label_->setWordWrap(true);
    if (type == CameraGroupType::Folder) {
        note_label_->setText(tr("This group was created from an import folder; making it a rig "
                                "replaces that tag."));
    } else if (type == CameraGroupType::Station) {
        note_label_->setText(tr("This group holds the cameras of one station; making it a rig "
                                "replaces that tag."));
    }
    note_label_->setVisible(!note_label_->text().isEmpty());
    root->addWidget(note_label_);
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    connect(buttons, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    root->addWidget(buttons);
}

bool CameraGroupDialog::rig() const { return rig_checkbox_->isChecked(); }

}  // namespace alphashape::gui
