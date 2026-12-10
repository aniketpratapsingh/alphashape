#pragma once

// TransformRasterDialog: the TransformRaster task's parameters as a form.
//
// The dialog is a TaskDialog (the generic parameter editors, validation and
// estimate row) with two additions:
//   * a source selector that lists the active chunk's elevation and orthomosaic
//     assets by label, so the user picks the asset by name rather than by id;
//   * a "Preview extent" line that shows the source grid's size and cell size,
//     read under the document lock when the dialog opens.
//
// The task's own parameters (projection, resolution, region, method, boundary,
// label, path, and the opt-in band transform) are the generic editors. Accepting
// the dialog submits the job through the job manager.

#include <cstdint>
#include <string>
#include <vector>

#include <QString>

#include "apps/gui/task_dialog.hpp"

class QComboBox;
class QLabel;

namespace alphashape::gui {

class GuiApp;

/// One selectable source asset.
struct RasterSource {
    std::string raster_type;  ///< "elevation" or "orthomosaic"
    std::int32_t asset_id = -1;
    QString label;
};

class TransformRasterDialog : public TaskDialog {
    Q_OBJECT

public:
    /// `chunk_id` is the chunk the job runs on; -1 disables OK.
    TransformRasterDialog(GuiApp& app, std::int32_t chunk_id, QWidget* parent = nullptr);

    /// The sources the dialog offers (read from the chunk when it was built).
    const std::vector<RasterSource>& sources() const { return sources_; }
    /// Select a source by index; writes raster_type and asset_id into the editors.
    bool select_source(int index);
    int selected_source() const;

    /// The chunk the job runs on.
    std::int32_t chunk_id() const { return chunk_id_; }

    /// Submit the job through the job manager and accept. False (the dialog stays
    /// open) when validation fails or there is no chunk.
    bool apply();

    QComboBox* source_combo() const { return source_combo_; }
    QLabel* extent_label() const { return extent_label_; }

private:
    void load_sources();

    GuiApp& app_;
    std::int32_t chunk_id_ = -1;
    std::vector<RasterSource> sources_;
    QComboBox* source_combo_ = nullptr;
    QLabel* extent_label_ = nullptr;
};

}  // namespace alphashape::gui
