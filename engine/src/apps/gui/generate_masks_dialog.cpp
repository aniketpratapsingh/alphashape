#include "apps/gui/generate_masks_dialog.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <QColor>
#include <QComboBox>
#include <QElapsedTimer>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QPainter>
#include <QPixmap>
#include <QPushButton>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "base/platform/env.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/mask/generate_masks_task.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/core/frame.hpp"
#include "common/io/camera_image.hpp"

namespace alphashape::gui {

namespace {

/// Longest side of one contact-sheet cell.
constexpr int kCellWidth = 160;
constexpr int kCellHeight = 120;

/// A mask as a grey cell no larger than kCellWidth x kCellHeight: white where the pixel is
/// used, black where it is masked. Samples (nearest) rather than scanning the whole mask.
QImage mask_cell(const Mask& mask) {
    const double scale = std::min({1.0, static_cast<double>(kCellWidth) / mask.width,
                                   static_cast<double>(kCellHeight) / mask.height});
    const int width = std::max(1, static_cast<int>(std::lround(mask.width * scale)));
    const int height = std::max(1, static_cast<int>(std::lround(mask.height * scale)));
    QImage cell(width, height, QImage::Format_Grayscale8);
    for (int y = 0; y < height; ++y) {
        uchar* row = cell.scanLine(y);
        const int source_y = std::min(mask.height - 1,
                                      static_cast<int>((static_cast<double>(y) + 0.5) / scale));
        for (int x = 0; x < width; ++x) {
            const int source_x = std::min(
                mask.width - 1, static_cast<int>((static_cast<double>(x) + 0.5) / scale));
            row[x] = mask.uses_pixel(source_x, source_y) ? uchar{255} : uchar{0};
        }
    }
    return cell;
}

}  // namespace

MaskPreview generate_mask_preview(GuiApp& app, const Params& params, int count, int budget_ms) {
    MaskPreview result;
    try {
        const std::string mode = params.get_string("masking_mode");
        if (mode == "model") {
            result.unavailable_reason =
                QObject::tr("Model masks need the model's geometry and are not previewed.");
            return result;
        }
        if (app.jobs().busy()) {
            result.unavailable_reason = QObject::tr("A task is running.");
            return result;
        }

        // A scratch document holding only the first photos' cameras: the generator edits the
        // chunk it is given, and the preview must leave the project alone. Frame paths are made
        // absolute so the scratch document (which has no location) resolves them.
        Document scratch;
        Chunk& target = scratch.workspace().add_chunk("preview");
        std::vector<std::string> labels;
        std::vector<std::int32_t> camera_ids;
        app.read_document([&](const Document& document) {
            const Chunk* chunk = document.active_chunk();
            if (chunk == nullptr) {
                return;
            }
            target.sensors() = chunk->sensors();
            for (const Camera& camera : chunk->cameras()) {
                if (static_cast<int>(labels.size()) >= count) {
                    break;
                }
                for (const std::shared_ptr<Frame>& frame : chunk->frames()) {
                    if (frame == nullptr || frame->camera_id() != camera.id) {
                        continue;
                    }
                    auto copy = std::make_shared<Frame>(*frame);
                    copy->set_path(
                        platform::path_to_utf8(resolve_frame_path(document, frame->path())));
                    target.frames().push_back(std::move(copy));
                    target.cameras().push_back(camera);
                    if (const Mask* existing = chunk->find_mask(camera.id)) {
                        target.set_mask(*existing);
                    }
                    labels.push_back(camera.label);
                    camera_ids.push_back(camera.id);
                    break;
                }
            }
        });
        if (labels.empty()) {
            result.unavailable_reason = QObject::tr("There are no photos to preview.");
            return result;
        }
        scratch.set_active_chunk_id(target.id());

        Params run = params;
        run.set("cameras", ParamValue(labels));
        QElapsedTimer timer;
        timer.start();
        Progress progress;
        progress.cancelled = [&timer, budget_ms]() { return timer.elapsed() > budget_ms; };
        GenerateMasksTask task;
        try {
            task.apply(scratch, run, progress);
        } catch (const CancelledError&) {
            result.unavailable_reason = QObject::tr("preview unavailable");
            return result;
        }
        for (const std::int32_t id : camera_ids) {
            if (const Mask* mask = target.find_mask(id); mask != nullptr && mask->is_valid()) {
                result.images.push_back(mask_cell(*mask));
            }
        }
        if (result.images.empty()) {
            result.unavailable_reason = QObject::tr("preview unavailable");
        }
    } catch (const std::exception& error) {
        result.images.clear();
        result.unavailable_reason = QString::fromUtf8(error.what());
    }
    return result;
}

QString GenerateMasksDialog::mode_description(const QString& mode) {
    if (mode == QLatin1String("alpha")) {
        return tr("Keeps the pixels the photo's alpha channel marks as opaque.");
    }
    if (mode == QLatin1String("file")) {
        return tr("Reads one mask image per photo, found by the file name template.");
    }
    if (mode == QLatin1String("background")) {
        return tr("Masks the pixels close to the background colour sampled at the corners; "
                  "for a subject on a plain backdrop.");
    }
    if (mode == QLatin1String("model")) {
        return tr("Masks everything the model does not cover, seen from each camera.");
    }
    if (mode == QLatin1String("ai")) {
        return tr("Cuts out the main subject with the U2-Net saliency model (download it in "
                  "Preferences first).");
    }
    if (mode == QLatin1String("defocus")) {
        return tr("Masks the regions of a photo that are out of focus.");
    }
    return {};
}

GenerateMasksDialog::GenerateMasksDialog(const TaskRegistry& registry, QSettings& settings,
                                         QWidget* parent)
    : TaskDialog("GenerateMasks", registry, settings, parent) {
    setObjectName(QStringLiteral("generateMasksDialog"));
    auto* root = qobject_cast<QVBoxLayout*>(layout());

    auto* box = new QGroupBox(tr("Mode and preview"), this);
    box->setObjectName(QStringLiteral("generate_masks.box"));
    auto* column = new QVBoxLayout(box);

    mode_help_ = new QLabel(box);
    mode_help_->setObjectName(QStringLiteral("generate_masks.mode_help"));
    mode_help_->setWordWrap(true);
    column->addWidget(mode_help_);

    auto* row = new QHBoxLayout();
    preview_button_ = new QPushButton(tr("Preview"), box);
    preview_button_->setObjectName(QStringLiteral("generate_masks.preview"));
    preview_button_->setToolTip(tr("Run the generator on the first three photos"));
    preview_button_->setEnabled(false);
    row->addWidget(preview_button_);
    preview_status_ = new QLabel(box);
    preview_status_->setObjectName(QStringLiteral("generate_masks.preview_status"));
    preview_status_->setWordWrap(true);
    row->addWidget(preview_status_, 1);
    column->addLayout(row);

    preview_sheet_ = new QLabel(box);
    preview_sheet_->setObjectName(QStringLiteral("generate_masks.preview_sheet"));
    preview_sheet_->setVisible(false);
    column->addWidget(preview_sheet_);

    // Above the estimate rows and the button box, which are the last widgets of the layout.
    if (root != nullptr) {
        root->insertWidget(std::max(0, root->count() - 3), box);
    }

    connect(preview_button_, &QPushButton::clicked, this, [this]() { refresh_preview(); });
    if (auto* mode = qobject_cast<QComboBox*>(editor("masking_mode"))) {
        connect(mode, &QComboBox::currentIndexChanged, this, [this](int) { update_mode_help(); });
    }
    update_mode_help();
}

QString GenerateMasksDialog::current_mode() const {
    if (const auto* mode = qobject_cast<const QComboBox*>(editor("masking_mode"))) {
        return mode->currentText();
    }
    return {};
}

void GenerateMasksDialog::set_value(const std::string& param, const ParamValue& value) {
    TaskDialog::set_value(param, value);
    update_mode_help();
}

void GenerateMasksDialog::reset_to_defaults() {
    TaskDialog::reset_to_defaults();
    update_mode_help();
}

void GenerateMasksDialog::update_mode_help() {
    mode_help_->setText(mode_description(current_mode()));
}

void GenerateMasksDialog::set_preview_provider(PreviewProvider provider) {
    provider_ = std::move(provider);
    preview_button_->setEnabled(static_cast<bool>(provider_));
}

void GenerateMasksDialog::refresh_preview() {
    if (!provider_ || !validate()) {
        return;
    }
    const MaskPreview preview = provider_(params());
    preview_images_ = preview.images;
    if (preview.images.empty()) {
        preview_sheet_->setVisible(false);
        preview_status_->setText(preview.unavailable_reason.isEmpty()
                                     ? tr("preview unavailable")
                                     : preview.unavailable_reason);
        return;
    }
    // The contact sheet: the masks side by side on a dark ground, white = kept.
    constexpr int kGap = 6;
    int width = kGap;
    int height = 0;
    for (const QImage& image : preview.images) {
        width += image.width() + kGap;
        height = std::max(height, image.height());
    }
    QImage sheet(width, height + 2 * kGap, QImage::Format_RGB32);
    sheet.fill(QColor(40, 40, 40));
    QPainter painter(&sheet);
    int x = kGap;
    for (const QImage& image : preview.images) {
        painter.drawImage(x, kGap, image);
        x += image.width() + kGap;
    }
    painter.end();
    preview_sheet_->setPixmap(QPixmap::fromImage(sheet));
    preview_sheet_->setVisible(true);
    preview_status_->setText(tr("White is kept, black is masked."));
}

}  // namespace alphashape::gui
