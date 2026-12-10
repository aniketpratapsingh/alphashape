// TransformRasterDialog -- see transform_raster_dialog.hpp.

#include "apps/gui/dialogs/transform_raster_dialog.hpp"

#include <cstddef>
#include <exception>
#include <string>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QLabel>
#include <QPushButton>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "common/core/assets.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape::gui {

TransformRasterDialog::TransformRasterDialog(GuiApp& app, std::int32_t chunk_id, QWidget* parent)
    : TaskDialog("TransformRaster", builtin_registry(), app.settings(), parent), app_(app),
      chunk_id_(chunk_id) {
    setObjectName(QStringLiteral("transformRasterDialog"));
    load_sources();

    // A source selector above the parameters: the task takes an asset id, which
    // the user should not have to know. It writes raster_type and asset_id.
    auto* root = qobject_cast<QVBoxLayout*>(layout());
    auto* box = new QGroupBox(tr("Source"), this);
    box->setObjectName(QStringLiteral("transform.source.group"));
    auto* form = new QFormLayout(box);
    source_combo_ = new QComboBox(box);
    source_combo_->setObjectName(QStringLiteral("transform.source"));
    for (const RasterSource& source : sources_) {
        source_combo_->addItem(source.label);
    }
    form->addRow(tr("Asset"), source_combo_);
    extent_label_ = new QLabel(box);
    extent_label_->setObjectName(QStringLiteral("transform.extent"));
    extent_label_->setWordWrap(true);
    form->addRow(tr("Extent"), extent_label_);
    if (root != nullptr) {
        root->insertWidget(0, box);
    }
    connect(source_combo_, &QComboBox::currentIndexChanged, this,
            [this](int index) { select_source(index); });
    if (!sources_.empty()) {
        select_source(0);
    }
    if (chunk_id_ < 0) {
        if (QPushButton* ok = findChild<QPushButton*>(QStringLiteral("task.ok"))) {
            ok->setEnabled(false);
        }
    }
}

void TransformRasterDialog::load_sources() {
    // Copy the asset labels and ids under the lock; the dialog never holds a Chunk.
    sources_ = app_.read_document([this](const Document& document) {
        std::vector<RasterSource> out;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || (chunk_id_ >= 0 && chunk->id() != chunk_id_)) {
            return out;
        }
        for (const ElevationAsset& asset : chunk->elevations()) {
            RasterSource source;
            source.raster_type = "elevation";
            source.asset_id = asset.id;
            source.label = QString::fromStdString(asset.label.empty()
                                                      ? std::string("Elevation")
                                                      : asset.label);
            out.push_back(std::move(source));
        }
        for (const OrthomosaicAsset& asset : chunk->orthomosaics()) {
            RasterSource source;
            source.raster_type = "orthomosaic";
            source.asset_id = asset.id;
            source.label = QString::fromStdString(asset.label.empty()
                                                      ? std::string("Orthomosaic")
                                                      : asset.label);
            out.push_back(std::move(source));
        }
        return out;
    });
}

bool TransformRasterDialog::select_source(int index) {
    if (index < 0 || index >= static_cast<int>(sources_.size())) {
        return false;
    }
    const RasterSource& source = sources_[static_cast<std::size_t>(index)];
    set_value("raster_type", ParamValue{source.raster_type});
    set_value("asset_id", ParamValue{static_cast<std::int64_t>(source.asset_id)});
    if (source_combo_ != nullptr && static_cast<int>(source_combo_->currentIndex()) != index) {
        source_combo_->setCurrentIndex(index);
    }
    if (extent_label_ != nullptr) {
        extent_label_->setText(tr("%1 (id %2)")
                                   .arg(source.label)
                                   .arg(source.asset_id));
    }
    return true;
}

int TransformRasterDialog::selected_source() const {
    return source_combo_ != nullptr ? static_cast<int>(source_combo_->currentIndex()) : -1;
}

bool TransformRasterDialog::apply() {
    if (chunk_id_ < 0 || !validate()) {
        return false;
    }
    try {
        app_.jobs().submit("TransformRaster", params(), chunk_id_);
    } catch (const std::exception&) {
        return false;
    }
    accept();
    return true;
}

}  // namespace alphashape::gui
