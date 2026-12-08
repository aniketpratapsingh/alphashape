#include "apps/gui/assign_image_dialog.hpp"

#include <algorithm>
#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <QDialogButtonBox>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QListWidget>
#include <QListWidgetItem>
#include <QPixmap>
#include <QPushButton>
#include <QSize>
#include <QSpinBox>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "apps/gui/photos_model.hpp"
#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/texture/transfer.hpp"
#include "common/commands/command.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"
#include "model/mesh/mesh.hpp"

namespace alphashape::gui {

namespace {

Chunk* find_chunk_in(Document& document, std::int32_t chunk_id) {
    for (auto& workspace : document.workspaces()) {
        if (Chunk* chunk = workspace->find_chunk(chunk_id)) {
            return chunk;
        }
    }
    return nullptr;
}

const Chunk* find_chunk_in(const Document& document, std::int32_t chunk_id) {
    for (const auto& workspace : document.workspaces()) {
        for (const std::shared_ptr<Chunk>& chunk : workspace->chunks()) {
            if (chunk != nullptr && chunk->id() == chunk_id) {
                return chunk.get();
            }
        }
    }
    return nullptr;
}

bool is_assign_key(const std::string& key) {
    const std::string prefix = texturing::kAssignImagePrefix;
    return key.compare(0, prefix.size(), prefix) == 0;
}

std::vector<std::pair<std::int32_t, std::string>> camera_labels(const Chunk& chunk) {
    std::vector<std::pair<std::int32_t, std::string>> cameras;
    cameras.reserve(chunk.cameras().size());
    for (const Camera& camera : chunk.cameras()) {
        cameras.emplace_back(camera.id, camera.label);
    }
    return cameras;
}

/// A camera can supply colour when it is enabled and aligned (BuildTexture builds a view only
/// for those, and an assignment to any other camera makes the run fail).
bool camera_is_usable(const Camera& camera) {
    return camera.enabled && camera.pose != Transform::Identity();
}

class AssignImagesCommand : public AbstractCommand {
public:
    AssignImagesCommand(std::int32_t chunk_id, std::vector<AssignedRange> ranges)
        : chunk_id_(chunk_id), ranges_(std::move(ranges)) {}

    std::string name() const override { return "Assign Images"; }

    void apply(Document& document) override {
        Chunk* chunk = find_chunk_in(document, chunk_id_);
        if (chunk == nullptr) {
            throw ValueError("Assign Images: chunk " + std::to_string(chunk_id_) + " does not exist");
        }
        std::vector<std::pair<std::string, std::string>> items;
        std::vector<std::pair<std::string, std::string>> assigned;
        for (const auto& item : chunk->meta().items) {
            if (!is_assign_key(item.first)) {
                items.push_back(item);
            }
        }
        for (const AssignedRange& range : ranges_) {
            const std::string key = assign_image_key(range.first, range.last);
            const std::string value = std::to_string(range.camera_id);
            const auto same = std::find_if(assigned.begin(), assigned.end(),
                                           [&key](const auto& item) { return item.first == key; });
            if (same != assigned.end()) {
                assigned.erase(same);  // the later entry wins and keeps its place at the end
            }
            assigned.emplace_back(key, value);
        }
        // Remember the pre-state once, so redo after undo restores the very same list.
        if (!captured_) {
            before_ = chunk->meta().items;
            captured_ = true;
        }
        items.insert(items.end(), assigned.begin(), assigned.end());
        chunk->meta().items = std::move(items);
    }

    void revert(Document& document) override {
        if (Chunk* chunk = find_chunk_in(document, chunk_id_); chunk != nullptr && captured_) {
            chunk->meta().items = before_;
        }
    }

private:
    std::int32_t chunk_id_;
    std::vector<AssignedRange> ranges_;
    bool captured_ = false;
    std::vector<std::pair<std::string, std::string>> before_;
};

}  // namespace

std::string assign_image_key(std::int64_t first, std::int64_t last) {
    std::string key = texturing::kAssignImagePrefix;
    key += std::to_string(first);
    if (last != first) {
        key += "-" + std::to_string(last);
    }
    return key;
}

std::vector<AssignedRange> read_assigned_ranges(const Chunk& chunk) {
    std::vector<AssignedRange> out;
    const auto cameras = camera_labels(chunk);
    const std::size_t faces = chunk.model().faces.size();
    for (const auto& item : chunk.meta().items) {
        if (!is_assign_key(item.first)) {
            continue;
        }
        Meta single;
        single.items.push_back(item);
        try {
            for (const texturing::FaceAssignment& a :
                 texturing::parse_assigned_images(single, faces, cameras)) {
                out.push_back(AssignedRange{a.first, a.last, a.camera_id});
            }
        } catch (const std::exception&) {
            // A stale entry (face range beyond the model, a removed camera) is not editable
            // here; it is dropped when the list is written back.
        }
    }
    return out;
}

std::vector<std::pair<std::int64_t, std::int64_t>> faces_inside_selection(
    const Mesh& mesh, const std::vector<std::uint8_t>& vertex_selection) {
    std::vector<std::pair<std::int64_t, std::int64_t>> ranges;
    const auto selected = [&](int vertex) {
        return vertex >= 0 && static_cast<std::size_t>(vertex) < vertex_selection.size() &&
               vertex_selection[static_cast<std::size_t>(vertex)] != 0;
    };
    for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
        const Eigen::Vector3i& face = mesh.faces[f];
        if (!selected(face[0]) || !selected(face[1]) || !selected(face[2])) {
            continue;
        }
        const auto index = static_cast<std::int64_t>(f);
        if (!ranges.empty() && ranges.back().second + 1 == index) {
            ranges.back().second = index;
        } else {
            ranges.emplace_back(index, index);
        }
    }
    return ranges;
}

std::unique_ptr<AbstractCommand> make_assign_images_command(std::int32_t chunk_id,
                                                            std::vector<AssignedRange> ranges) {
    return std::make_unique<AssignImagesCommand>(chunk_id, std::move(ranges));
}

// --- AssignImageDialog ------------------------------------------------------------------------

AssignImageDialog::AssignImageDialog(GuiApp& app, std::int32_t chunk_id,
                                     std::vector<std::uint8_t> vertex_selection, QWidget* parent)
    : QDialog(parent), app_(app), chunk_id_(chunk_id), selection_(std::move(vertex_selection)) {
    setObjectName(QStringLiteral("assign_images_dialog"));
    setWindowTitle(tr("Assign Images"));
    setMinimumSize(560, 420);

    app_.read_document([this](const Document& document) {
        const Chunk* chunk = find_chunk_in(document, chunk_id_);
        if (chunk == nullptr) {
            return;
        }
        face_count_ = chunk->model().faces.size();
        original_ = read_assigned_ranges(*chunk);
        for (const Camera& camera : chunk->cameras()) {
            CameraRow row;
            row.id = camera.id;
            row.label = QString::fromStdString(camera.label);
            row.usable = camera_is_usable(camera);
            for (const std::shared_ptr<Frame>& frame : chunk->frames()) {
                if (frame != nullptr && frame->camera_id() == camera.id) {
                    row.path = QString::fromStdString(
                        platform::path_to_utf8(resolve_frame_path(document, frame->path())));
                    break;
                }
            }
            rows_.push_back(std::move(row));
        }
    });
    pending_ = original_;
    selection_has_flags_ = std::any_of(selection_.begin(), selection_.end(),
                                       [](std::uint8_t flag) { return flag != 0; });

    thumbnails_ = new ThumbnailCache(this);

    auto* layout = new QVBoxLayout(this);
    info_ = new QLabel(this);
    info_->setObjectName(QStringLiteral("assign.info"));
    info_->setWordWrap(true);
    layout->addWidget(info_);

    auto* columns = new QHBoxLayout();
    layout->addLayout(columns, 1);

    auto* left = new QVBoxLayout();
    left->addWidget(new QLabel(tr("Cameras"), this));
    cameras_ = new QListWidget(this);
    cameras_->setObjectName(QStringLiteral("assign.cameras"));
    cameras_->setViewMode(QListView::IconMode);
    cameras_->setIconSize(QSize(ThumbnailCache::kMaxWidth / 2, ThumbnailCache::kMaxHeight / 2));
    cameras_->setResizeMode(QListView::Adjust);
    cameras_->setMovement(QListView::Static);
    cameras_->setWrapping(true);
    cameras_->setSelectionMode(QAbstractItemView::SingleSelection);
    cameras_->setAccessibleName(tr("Cameras"));
    left->addWidget(cameras_, 1);
    columns->addLayout(left, 3);

    auto* right = new QVBoxLayout();
    right->addWidget(new QLabel(tr("Faces"), this));
    auto* range = new QHBoxLayout();
    first_ = new QSpinBox(this);
    first_->setObjectName(QStringLiteral("assign.first"));
    last_ = new QSpinBox(this);
    last_->setObjectName(QStringLiteral("assign.last"));
    const int max_face = face_count_ > 0 ? static_cast<int>(std::min<std::size_t>(face_count_ - 1U, 2147483647U)) : 0;
    for (QSpinBox* box : {first_, last_}) {
        box->setRange(0, max_face);
        box->setEnabled(face_count_ > 0);
    }
    last_->setValue(max_face);
    first_->setAccessibleName(tr("First face"));
    last_->setAccessibleName(tr("Last face"));
    range->addWidget(first_);
    range->addWidget(new QLabel(tr("to"), this));
    range->addWidget(last_);
    right->addLayout(range);
    assign_button_ = new QPushButton(tr("Assign Range"), this);
    assign_button_->setObjectName(QStringLiteral("assign.assign"));
    selection_button_ = new QPushButton(tr("Assign Viewport Selection"), this);
    selection_button_->setObjectName(QStringLiteral("assign.selection"));
    right->addWidget(assign_button_);
    right->addWidget(selection_button_);
    right->addWidget(new QLabel(tr("Assignments"), this));
    assignments_ = new QListWidget(this);
    assignments_->setObjectName(QStringLiteral("assign.assignments"));
    assignments_->setAccessibleName(tr("Assignments"));
    right->addWidget(assignments_, 1);
    remove_button_ = new QPushButton(tr("Remove"), this);
    remove_button_->setObjectName(QStringLiteral("assign.remove"));
    clear_button_ = new QPushButton(tr("Clear"), this);
    clear_button_->setObjectName(QStringLiteral("assign.clear"));
    auto* edit_row = new QHBoxLayout();
    edit_row->addWidget(remove_button_);
    edit_row->addWidget(clear_button_);
    right->addLayout(edit_row);
    columns->addLayout(right, 2);

    buttons_ = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons_->setObjectName(QStringLiteral("assign.buttons"));
    connect(buttons_, &QDialogButtonBox::accepted, this, &QDialog::accept);
    connect(buttons_, &QDialogButtonBox::rejected, this, &QDialog::reject);
    layout->addWidget(buttons_);

    for (const CameraRow& row : rows_) {
        auto* item = new QListWidgetItem(camera_label(row.id), cameras_);
        item->setData(Qt::UserRole, row.id);
        item->setToolTip(row.usable ? QString::fromStdString(std::string())
                                    : tr("This photo is disabled or not aligned, so it cannot "
                                         "supply texture."));
        if (!row.usable) {
            item->setFlags(item->flags() & ~(Qt::ItemIsEnabled | Qt::ItemIsSelectable));
        }
    }
    refresh_thumbnails();
    connect(thumbnails_, &ThumbnailCache::ready, this, [this]() { refresh_thumbnails(); });

    connect(assign_button_, &QPushButton::clicked, this, [this]() { assign_range_from_editor(); });
    connect(selection_button_, &QPushButton::clicked, this,
            [this]() { assign_viewport_selection(); });
    connect(remove_button_, &QPushButton::clicked, this,
            [this]() { remove_pending(assignments_->currentRow()); });
    connect(clear_button_, &QPushButton::clicked, this, [this]() { clear_pending(); });
    connect(cameras_, &QListWidget::itemSelectionChanged, this, [this]() { update_buttons(); });
    connect(assignments_, &QListWidget::currentRowChanged, this, [this]() { update_buttons(); });
    connect(first_, &QSpinBox::valueChanged, this, [this](int value) {
        if (last_->value() < value) {
            last_->setValue(value);
        }
    });
    connect(last_, &QSpinBox::valueChanged, this, [this](int value) {
        if (first_->value() > value) {
            first_->setValue(value);
        }
    });

    rebuild_pending_list();
    update_buttons();
}

AssignImageDialog::~AssignImageDialog() = default;

QString AssignImageDialog::camera_label(std::int32_t camera_id) const {
    for (const CameraRow& row : rows_) {
        if (row.id == camera_id) {
            return row.label.isEmpty() ? tr("Camera %1").arg(camera_id)
                                       : QStringLiteral("%1 (%2)").arg(row.label).arg(camera_id);
        }
    }
    return tr("Camera %1").arg(camera_id);
}

std::vector<std::int32_t> AssignImageDialog::listed_cameras() const {
    std::vector<std::int32_t> ids;
    ids.reserve(rows_.size());
    for (const CameraRow& row : rows_) {
        ids.push_back(row.id);
    }
    return ids;
}

std::vector<std::int32_t> AssignImageDialog::assignable_cameras() const {
    std::vector<std::int32_t> ids;
    for (const CameraRow& row : rows_) {
        if (row.usable) {
            ids.push_back(row.id);
        }
    }
    return ids;
}

bool AssignImageDialog::select_camera(std::int32_t camera_id) {
    for (int i = 0; i < cameras_->count(); ++i) {
        QListWidgetItem* item = cameras_->item(i);
        if (item->data(Qt::UserRole).toInt() == camera_id &&
            (item->flags() & Qt::ItemIsSelectable) != 0) {
            cameras_->setCurrentItem(item);
            item->setSelected(true);
            return true;
        }
    }
    return false;
}

std::optional<std::int32_t> AssignImageDialog::selected_camera() const {
    const QList<QListWidgetItem*> items = cameras_->selectedItems();
    if (items.isEmpty()) {
        return std::nullopt;
    }
    return static_cast<std::int32_t>(items.front()->data(Qt::UserRole).toInt());
}

bool AssignImageDialog::assign(std::int64_t first, std::int64_t last, std::int32_t camera_id) {
    error_.clear();
    if (face_count_ == 0) {
        error_ = tr("The model has no faces.");
        return false;
    }
    if (first < 0 || last < first || static_cast<std::uint64_t>(last) >= face_count_) {
        error_ = tr("Faces %1 to %2 are outside the model's %3 faces.")
                     .arg(first)
                     .arg(last)
                     .arg(static_cast<qulonglong>(face_count_));
        return false;
    }
    const std::vector<std::int32_t> usable = assignable_cameras();
    if (std::find(usable.begin(), usable.end(), camera_id) == usable.end()) {
        error_ = tr("Camera %1 cannot supply texture (missing, disabled or not aligned).")
                     .arg(camera_id);
        return false;
    }
    const AssignedRange added{first, last, camera_id};
    // The same range assigned twice keeps only the latest camera, as the command writes it.
    const auto same = std::find_if(pending_.begin(), pending_.end(), [&](const AssignedRange& r) {
        return r.first == first && r.last == last;
    });
    if (same != pending_.end()) {
        pending_.erase(same);
    }
    pending_.push_back(added);
    rebuild_pending_list();
    return true;
}

bool AssignImageDialog::assign_range_from_editor() {
    const std::optional<std::int32_t> camera = selected_camera();
    if (!camera) {
        error_ = tr("Select a camera first.");
        return false;
    }
    return assign(first_->value(), last_->value(), *camera);
}

int AssignImageDialog::assign_viewport_selection() {
    error_.clear();
    const std::optional<std::int32_t> camera = selected_camera();
    if (!camera) {
        error_ = tr("Select a camera first.");
        return 0;
    }
    std::vector<std::pair<std::int64_t, std::int64_t>> ranges;
    app_.read_document([&](const Document& document) {
        if (const Chunk* chunk = find_chunk_in(document, chunk_id_); chunk != nullptr) {
            ranges = faces_inside_selection(chunk->model(), selection_);
        }
    });
    if (ranges.empty()) {
        error_ = tr("No face lies fully inside the viewport selection.");
        return 0;
    }
    int added = 0;
    for (const auto& range : ranges) {
        if (assign(range.first, range.second, *camera)) {
            ++added;
        }
    }
    return added;
}

bool AssignImageDialog::remove_pending(int row) {
    if (row < 0 || static_cast<std::size_t>(row) >= pending_.size()) {
        return false;
    }
    pending_.erase(pending_.begin() + row);
    rebuild_pending_list();
    return true;
}

void AssignImageDialog::clear_pending() {
    pending_.clear();
    rebuild_pending_list();
}

void AssignImageDialog::rebuild_pending_list() {
    assignments_->clear();
    for (const AssignedRange& range : pending_) {
        const QString faces = range.first == range.last
                                  ? tr("Face %1").arg(range.first)
                                  : tr("Faces %1 - %2").arg(range.first).arg(range.last);
        assignments_->addItem(QStringLiteral("%1  ->  %2").arg(faces, camera_label(range.camera_id)));
    }
    info_->setText(tr("%1 faces. %2 assignment(s). Faces without an assignment are textured from "
                      "their best views. Enable \"use_assigned_images\" in Build Texture to "
                      "apply these.")
                       .arg(static_cast<qulonglong>(face_count_))
                       .arg(pending_.size()));
    update_buttons();
}

void AssignImageDialog::refresh_thumbnails() {
    for (int i = 0; i < cameras_->count() && static_cast<std::size_t>(i) < rows_.size(); ++i) {
        const CameraRow& row = rows_[static_cast<std::size_t>(i)];
        if (row.path.isEmpty()) {
            continue;
        }
        const QPixmap pixmap = thumbnails_->pixmap(row.path);
        if (!pixmap.isNull()) {
            cameras_->item(i)->setIcon(QIcon(pixmap));
        }
    }
}

void AssignImageDialog::update_buttons() {
    if (assign_button_ == nullptr) {
        return;
    }
    const bool has_camera = selected_camera().has_value();
    assign_button_->setEnabled(has_camera && face_count_ > 0);
    selection_button_->setEnabled(has_camera && selection_has_flags_);
    remove_button_->setEnabled(assignments_->currentRow() >= 0);
    clear_button_->setEnabled(!pending_.empty());
}

bool AssignImageDialog::commit() {
    if (pending_ == original_) {
        return false;
    }
    app_.execute(make_assign_images_command(chunk_id_, pending_));
    original_ = pending_;
    changed_ = true;
    return true;
}

void AssignImageDialog::accept() {
    try {
        commit();
    } catch (const std::exception& problem) {
        error_ = QString::fromUtf8(problem.what());
        info_->setText(error_);
        return;  // stay open: the edit was rejected
    }
    QDialog::accept();
}

}  // namespace alphashape::gui
