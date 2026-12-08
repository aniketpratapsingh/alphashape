#pragma once

// Assign Images: pin faces of the model to one camera's photo for the next BuildTexture run.
//
// BuildTexture with use_assigned_images reads the chunk meta entries "AssignImage/<faces>" (a
// face "12" or an inclusive range "10-40") whose value names a camera; those faces then take
// their colour from that camera only. This dialog edits exactly those entries: a camera list
// with thumbnails, a face range (or the faces fully inside the viewport's vertex selection),
// the pending assignments, and one undoable command on OK.
//
// The pure pieces (reading the entries, the face ranges of a vertex selection, the command) are
// free functions so the tests exercise them without a window.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QDialog>
#include <QHash>
#include <QString>

QT_BEGIN_NAMESPACE
class QDialogButtonBox;
class QLabel;
class QListWidget;
class QListWidgetItem;
class QPushButton;
class QSpinBox;
QT_END_NAMESPACE

namespace alphashape {

class AbstractCommand;
class Chunk;
struct Mesh;

}  // namespace alphashape

namespace alphashape::gui {

class GuiApp;
class ThumbnailCache;

/// Faces first..last (inclusive) take their colour from `camera_id`.
struct AssignedRange {
    std::int64_t first = 0;
    std::int64_t last = 0;
    std::int32_t camera_id = -1;

    bool operator==(const AssignedRange& other) const {
        return first == other.first && last == other.last && camera_id == other.camera_id;
    }
};

/// "AssignImage/12" or "AssignImage/10-40".
std::string assign_image_key(std::int64_t first, std::int64_t last);

/// The assignments recorded in `chunk`'s meta, in key order. An entry that does not parse or
/// names no camera of the chunk is skipped (the dialog never throws over stale meta).
std::vector<AssignedRange> read_assigned_ranges(const Chunk& chunk);

/// Inclusive face ranges whose three vertices are all flagged in `vertex_selection` (one flag
/// per vertex; a short or empty selection selects nothing).
std::vector<std::pair<std::int64_t, std::int64_t>> faces_inside_selection(
    const Mesh& mesh, const std::vector<std::uint8_t>& vertex_selection);

/// One undoable command that replaces every "AssignImage/*" meta entry of the chunk by
/// `ranges` (later entries win over earlier ones on overlap, as BuildTexture applies them; two
/// entries with the same range collapse into the later one). Other meta entries are untouched.
std::unique_ptr<AbstractCommand> make_assign_images_command(std::int32_t chunk_id,
                                                            std::vector<AssignedRange> ranges);

class AssignImageDialog : public QDialog {
    Q_OBJECT

public:
    /// `vertex_selection` is the viewport's model selection (may be empty).
    AssignImageDialog(GuiApp& app, std::int32_t chunk_id, std::vector<std::uint8_t> vertex_selection,
                      QWidget* parent = nullptr);
    ~AssignImageDialog() override;

    QListWidget* camera_list() const { return cameras_; }
    QListWidget* assignment_list() const { return assignments_; }
    QSpinBox* first_face_edit() const { return first_; }
    QSpinBox* last_face_edit() const { return last_; }

    std::size_t face_count() const { return face_count_; }
    /// The camera ids the list offers, in list order (cameras that cannot supply colour are
    /// listed greyed out and are not assignable).
    std::vector<std::int32_t> listed_cameras() const;
    std::vector<std::int32_t> assignable_cameras() const;

    /// Select a camera row by id; false when it is not listed or not assignable.
    bool select_camera(std::int32_t camera_id);
    std::optional<std::int32_t> selected_camera() const;

    /// The pending list (starts as what the chunk records).
    const std::vector<AssignedRange>& pending() const { return pending_; }
    /// Add faces first..last to `camera_id`. False (and error() says why) when the range is
    /// outside the model or the camera is not assignable.
    bool assign(std::int64_t first, std::int64_t last, std::int32_t camera_id);
    /// Assign the face range of the two spin boxes to the selected camera.
    bool assign_range_from_editor();
    /// Assign the faces fully inside the viewport selection to the selected camera. Returns the
    /// number of ranges added (0 when nothing is selected or no camera is chosen).
    int assign_viewport_selection();
    bool remove_pending(int row);
    void clear_pending();
    QString error() const { return error_; }

    /// Write the pending list as one command ("Assign Images"). Nothing is pushed when it equals
    /// what the chunk already records. Returns true when the document was changed.
    bool commit();

    /// True once commit() changed the document.
    bool changed() const { return changed_; }

    void accept() override;

private:
    void rebuild_pending_list();
    void refresh_thumbnails();
    void update_buttons();
    QString camera_label(std::int32_t camera_id) const;

    GuiApp& app_;
    std::int32_t chunk_id_;
    std::vector<std::uint8_t> selection_;
    std::size_t face_count_ = 0;
    bool selection_has_flags_ = false;
    std::vector<AssignedRange> original_;
    std::vector<AssignedRange> pending_;
    QString error_;
    bool changed_ = false;

    struct CameraRow {
        std::int32_t id = -1;
        QString label;
        QString path;
        bool usable = false;
    };
    std::vector<CameraRow> rows_;
    ThumbnailCache* thumbnails_ = nullptr;

    QListWidget* cameras_ = nullptr;
    QListWidget* assignments_ = nullptr;
    QSpinBox* first_ = nullptr;
    QSpinBox* last_ = nullptr;
    QLabel* info_ = nullptr;
    QPushButton* assign_button_ = nullptr;
    QPushButton* selection_button_ = nullptr;
    QPushButton* remove_button_ = nullptr;
    QPushButton* clear_button_ = nullptr;
    QDialogButtonBox* buttons_ = nullptr;
};

}  // namespace alphashape::gui
