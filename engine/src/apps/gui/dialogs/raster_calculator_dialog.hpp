#pragma once

// RasterCalculatorDialog: build a band expression, preview it, and run it as a
// TransformRaster job.
//
// The dialog is a small expression editor over the active orthomosaic's bands
// (B1..B8, the RGBA channels of the ortho are B1..B4). A preset combo fills the
// expression with a vegetation index (NDVI, GNDVI, NDRE, EVI, SAVI) and points
// the band selectors at the physical bands the index names (NIR, Red, ...); the
// selectors map each physical band to a source band, which becomes the task's
// `band_map`.
//
// Preview. The bands are read once, downsampled to at most kPreviewMax on the
// long side, inside the document read lock, so the dialog never holds a Chunk
// pointer and never copies a full-resolution orthomosaic. The preview itself
// (evaluate the expression, map through the palette) runs on a worker thread
// from that downsampled copy; the GUI thread only paints the finished image.
// The value range (min/max) of the valid cells is shown beside the image.
//
// Apply. The dialog submits a TransformRaster job with the chosen transform
// (index, pseudocolour or falsecolour), the expression, the band map and the
// palette. The job manager owns the run; the dialog closes on accept.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <QDialog>
#include <QImage>
#include <QString>

#include "common/algorithm/raster/raster_transform.hpp"
#include "common/tasks/params.hpp"
#include "model/raster/band_image.hpp"
#include "model/raster/geo_raster.hpp"

class QComboBox;
class QDialogButtonBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTimer;

namespace alphashape::gui {

class GuiApp;

/// The result of one preview run: the index raster on the downsampled grid, its
/// valid value range, and the colour image the dialog shows.
struct RasterPreview {
    GeoRaster<float> values;
    QImage image;
    double min = 0.0;
    double max = 0.0;
    bool has_range = false;
};

class RasterCalculatorDialog : public QDialog {
    Q_OBJECT

public:
    /// Long side of the preview, in cells.
    static constexpr int kPreviewMax = 1024;

    /// One preview run's shared state, written by the worker and read by the
    /// dialog's poll timer. The worker never touches the dialog.
    struct PreviewState;

    /// `chunk_id` is the chunk the Apply job runs on; -1 disables Apply (a
    /// preview-only dialog, which is what the tests use).
    RasterCalculatorDialog(GuiApp& app, std::int32_t chunk_id, QWidget* parent = nullptr);
    ~RasterCalculatorDialog() override;
    /// The bands the dialog works on. A copy is kept, downsampled to
    /// kPreviewMax on the long side. The application loads them from the active
    /// orthomosaic; a test supplies a synthetic raster.
    void set_bands(BandImage bands);
    const BandImage& bands() const;

    /// Read the active orthomosaic's RGBA channels as a 4-band image, downsampled
    /// inside the document read lock. Returns false when the chunk has no ortho.
    bool load_bands_from_document();

    /// The expression text.
    QString expression() const;
    void set_expression(const QString& text);

    /// Select a preset by name ("" or "None" clears it). Fills the expression and
    /// the band selectors. False for an unknown name.
    bool set_preset(const QString& name);
    QString preset() const;

    /// Point a physical band ("NIR", "Red", "Green", "RedEdge", "Blue") at a
    /// 1-based source band. False for an unknown physical band or a band outside
    /// 1..bands().band.
    bool set_band_selection(const QString& physical, int band);
    int band_selection(const QString& physical) const;

    /// The band map the current preset and selectors describe, in the order the
    /// preset's expression expects (empty for a custom expression).
    std::vector<int> band_map() const;

    /// The transform Apply submits.
    RasterTransformType transform() const;
    void set_transform(RasterTransformType type);

    /// The palette for the preview and a pseudocolour Apply.
    QString palette() const;
    void set_palette(const QString& name);

    /// Recompute the preview on a worker thread from the current expression.
    void refresh_preview();
    /// Block until the running preview finishes (or `timeout_ms` passes). Test hook.
    bool wait_for_preview(int timeout_ms = 5000);
    bool preview_ready() const;
    /// The last preview (empty until one finishes).
    const RasterPreview& preview() const { return preview_; }
    /// The index value at a cell of the downsampled grid, or NaN when the cell is
    /// outside it or invalid. Test hook.
    double preview_value(int col, int row) const;
    int preview_width() const;
    int preview_height() const;

    /// The inline error text ("" when the expression parses).
    QString error_text() const;
    /// The 0-based character position of the parse error, or -1.
    int error_position() const;
    /// True when the expression parses and a chunk is set: Apply is enabled.
    bool can_apply() const;

    /// Build the TransformRaster params the current fields describe. Throws
    /// ValueError for an expression that does not parse.
    Params params() const;
    /// Submit the job through the job manager and accept. False (and the dialog
    /// stays open) when the expression is bad or there is no chunk.
    bool apply();

    // Widgets, for the offscreen tests.
    QLineEdit* expression_edit() const { return expression_edit_; }
    QComboBox* preset_combo() const { return preset_combo_; }
    QComboBox* transform_combo() const { return transform_combo_; }
    QComboBox* palette_combo() const { return palette_combo_; }
    QLabel* error_label() const { return error_label_; }
    QLabel* range_label() const { return range_label_; }
    QLabel* preview_label() const { return preview_label_; }
    QPushButton* apply_button() const;

private:
    void build_ui();
    void on_preset_changed();
    void on_expression_edited();
    void poll_preview();
    void apply_preview(PreviewState& state);
    void update_apply_state();
    /// The physical bands the current preset needs, in expression order.
    std::vector<std::string> needed_bands() const;

    GuiApp& app_;
    std::int32_t chunk_id_ = -1;
    /// The downsampled bands, shared with the preview jobs so a job does not copy them.
    std::shared_ptr<const BandImage> bands_;
    RasterPreview preview_;
    std::shared_ptr<PreviewState> state_;
    QTimer* poll_timer_ = nullptr;
    int generation_ = 0;

    QLineEdit* expression_edit_ = nullptr;
    QComboBox* preset_combo_ = nullptr;
    QComboBox* transform_combo_ = nullptr;
    QComboBox* palette_combo_ = nullptr;
    QComboBox* band_combos_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    QLabel* error_label_ = nullptr;
    /// The current parse error text ("" when the expression parses). Kept apart
    /// from the label so it is readable while the dialog is not shown.
    QString error_text_;
    QLabel* range_label_ = nullptr;
    QLabel* preview_label_ = nullptr;
    QDialogButtonBox* buttons_ = nullptr;
};

}  // namespace alphashape::gui
