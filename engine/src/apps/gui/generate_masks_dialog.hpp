#pragma once

// GenerateMasksDialog: the Generate Masks task dialog (WP-15.15, M15 section 4.10).
//
// A TaskDialog (the parameter editors, estimate and validation are the generic ones) with two
// additions under the parameters:
//   * a one-line explanation of the masking mode currently chosen, which follows the mode box;
//   * a Preview button that runs the same generator on the first three photos and shows the
//     resulting masks as a contact sheet (white = kept, black = masked). The preview works on a
//     scratch copy of those photos' cameras, so the project is untouched, and it has a budget
//     of two seconds; past it the sheet says "preview unavailable". The modes that need the
//     model geometry (model) are not previewed.
//
// How the preview is computed is the provider's business (default: generate_mask_preview()
// below), so a test can supply its own.

#include <functional>
#include <vector>

#include <QImage>
#include <QString>

#include "apps/gui/task_dialog.hpp"

class QLabel;
class QPushButton;

namespace alphashape::gui {

class GuiApp;

/// What a preview run produced: up to three mask images, or why there are none.
struct MaskPreview {
    std::vector<QImage> images;
    QString unavailable_reason;
};

/// Run GenerateMasks with `params` on the first `count` photos of the active chunk, on a
/// scratch copy, within `budget_ms`. Never throws; a failure, the budget, or a mode that
/// cannot be previewed comes back as `unavailable_reason`.
MaskPreview generate_mask_preview(GuiApp& app, const Params& params, int count = 3,
                                  int budget_ms = 2000);

class GenerateMasksDialog : public TaskDialog {
    Q_OBJECT

public:
    using PreviewProvider = std::function<MaskPreview(const Params&)>;

    GenerateMasksDialog(const TaskRegistry& registry, QSettings& settings,
                        QWidget* parent = nullptr);

    /// One line saying what `mode` does ("" for an unknown mode).
    static QString mode_description(const QString& mode);

    /// The masking mode currently chosen.
    QString current_mode() const;
    /// The explanation under the parameters.
    QLabel* mode_help() const { return mode_help_; }
    QPushButton* preview_button() const { return preview_button_; }
    /// The contact sheet (a pixmap) and the status line next to it.
    QLabel* preview_sheet() const { return preview_sheet_; }
    QLabel* preview_status() const { return preview_status_; }

    /// Supply the preview computation; without one the button is disabled.
    void set_preview_provider(PreviewProvider provider);
    /// What the Preview button does: validate, run the provider, show the result.
    void refresh_preview();
    /// TaskDialog loads editors with their signals blocked, so the explanation is refreshed here.
    void set_value(const std::string& param, const ParamValue& value) override;
    void reset_to_defaults() override;
    /// The images of the last preview (empty when it was unavailable).
    const std::vector<QImage>& preview_images() const { return preview_images_; }

private:
    void update_mode_help();

    QLabel* mode_help_ = nullptr;
    QPushButton* preview_button_ = nullptr;
    QLabel* preview_sheet_ = nullptr;
    QLabel* preview_status_ = nullptr;
    PreviewProvider provider_;
    std::vector<QImage> preview_images_;
};

}  // namespace alphashape::gui
