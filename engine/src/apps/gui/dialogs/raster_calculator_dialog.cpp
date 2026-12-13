// RasterCalculatorDialog -- see raster_calculator_dialog.hpp.

#include "apps/gui/dialogs/raster_calculator_dialog.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <QComboBox>
#include <QDialogButtonBox>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QLineEdit>
#include <QPixmap>
#include <QPushButton>
#include <QRunnable>
#include <QThreadPool>
#include <QTimer>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "base/utils/error.hpp"
#include "common/algorithm/elevation/palette.hpp"
#include "common/algorithm/raster/indices.hpp"
#include "common/algorithm/raster/raster_calculator.hpp"
#include "common/core/chunk.hpp"
#include "common/core/document.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape::gui {

namespace {

/// The physical bands a preset can name, in the order the band selectors are
/// laid out. The first five are the ones the built-in indices use.
const char* const kPhysicalBands[] = {"NIR", "Red", "Green", "RedEdge", "Blue"};

/// The default source band each physical band maps to when a preset is chosen:
/// a common 4-band layout (Blue, Green, Red, NIR) puts NIR at 4, Red at 3,
/// Green at 2 and Blue at 1; RedEdge has no default and stays at 1.
int default_band_for(const std::string& physical) {
    if (physical == "NIR") {
        return 4;
    }
    if (physical == "Red") {
        return 3;
    }
    if (physical == "Green") {
        return 2;
    }
    if (physical == "Blue") {
        return 1;
    }
    return 1;
}

/// Downsample `source` to at most `max_side` on its long side by box-filtering
/// whole blocks. A source already within the bound is returned unchanged.
BandImage downsample(const BandImage& source, int max_side) {
    if (source.empty() || max_side <= 0) {
        return source;
    }
    const int width = source.width();
    const int height = source.height();
    const int long_side = std::max(width, height);
    if (long_side <= max_side) {
        return source;
    }
    const int factor = (long_side + max_side - 1) / max_side;
    const int out_w = std::max(1, width / factor);
    const int out_h = std::max(1, height / factor);
    BandImage out;
    out.bands = source.bands;
    out.bits = source.bits;
    out.planes.reserve(source.planes.size());
    for (const GeoRaster<float>& plane : source.planes) {
        GeoRaster<float> reduced;
        reduced.grid = plane.grid;
        reduced.grid.width = out_w;
        reduced.grid.height = out_h;
        reduced.grid.pixel_size_x = plane.grid.pixel_size_x * static_cast<double>(factor);
        reduced.grid.pixel_size_y = plane.grid.pixel_size_y * static_cast<double>(factor);
        reduced.channels = 1;
        reduced.data.assign(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h),
                            std::numeric_limits<float>::quiet_NaN());
        for (int row = 0; row < out_h; ++row) {
            for (int col = 0; col < out_w; ++col) {
                double sum = 0.0;
                int count = 0;
                for (int dr = 0; dr < factor; ++dr) {
                    for (int dc = 0; dc < factor; ++dc) {
                        const int sc = col * factor + dc;
                        const int sr = row * factor + dr;
                        if (sc >= width || sr >= height) {
                            continue;
                        }
                        const float v = plane.at(sc, sr);
                        if (std::isfinite(v)) {
                            sum += static_cast<double>(v);
                            ++count;
                        }
                    }
                }
                if (count > 0) {
                    reduced.at(col, row) = static_cast<float>(sum / static_cast<double>(count));
                }
            }
        }
        out.planes.push_back(std::move(reduced));
    }
    return out;
}

/// The valid value range of `raster` (min, max); false when no cell is finite.
bool valid_range(const GeoRaster<float>& raster, double* lo, double* hi) {
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -min_v;
    for (const float v : raster.data) {
        if (std::isfinite(v)) {
            min_v = std::min(min_v, static_cast<double>(v));
            max_v = std::max(max_v, static_cast<double>(v));
        }
    }
    if (!(max_v >= min_v)) {
        return false;
    }
    *lo = min_v;
    *hi = max_v;
    return true;
}

/// Map an index raster through a palette (or grey) into an RGBA image.
QImage colourise(const GeoRaster<float>& values, const std::string& palette) {
    const RasterGrid& grid = values.grid;
    if (grid.width <= 0 || grid.height <= 0) {
        return QImage();
    }
    double lo = 0.0;
    double hi = 1.0;
    if (!valid_range(values, &lo, &hi) || !(hi > lo)) {
        lo = 0.0;
        hi = 1.0;
    }
    const double range = hi - lo;
    std::vector<elevation::Rgb> lut;
    bool use_lut = false;
    try {
        lut = elevation::build_lut(elevation::palette_stops(palette), 256);
        use_lut = !lut.empty();
    } catch (const std::exception&) {
        use_lut = false;
    }
    QImage image(grid.width, grid.height, QImage::Format_RGBA8888);
    for (int row = 0; row < grid.height; ++row) {
        auto* line = image.scanLine(row);
        for (int col = 0; col < grid.width; ++col) {
            const float v = values.at(col, row);
            const std::size_t o = static_cast<std::size_t>(col) * 4U;
            if (!std::isfinite(v)) {
                line[o] = std::uint8_t{0};
                line[o + 1U] = std::uint8_t{0};
                line[o + 2U] = std::uint8_t{0};
                line[o + 3U] = std::uint8_t{0};
                continue;
            }
            const double t = range > 0.0 ? std::clamp((static_cast<double>(v) - lo) / range, 0.0, 1.0)
                                         : 0.0;
            if (use_lut) {
                const std::size_t index = static_cast<std::size_t>(
                    std::clamp(t * 255.0, 0.0, 255.0));
                const elevation::Rgb& rgb = lut[index];
                line[o] = rgb[0];
                line[o + 1U] = rgb[1];
                line[o + 2U] = rgb[2];
            } else {
                const auto grey = static_cast<std::uint8_t>(std::clamp(t * 255.0, 0.0, 255.0));
                line[o] = grey;
                line[o + 1U] = grey;
                line[o + 2U] = grey;
            }
            line[o + 3U] = std::uint8_t{255};
        }
    }
    return image;
}

}  // namespace

/// The shared state of one preview run. The worker fills `values`/`image` and
/// sets `done`; the dialog's poll timer reads them on the GUI thread.
struct RasterCalculatorDialog::PreviewState {
    std::atomic<bool> done{false};
    std::atomic<bool> failed{false};
    int generation = 0;
    GeoRaster<float> values;
    QImage image;
    double min = 0.0;
    double max = 0.0;
    bool has_range = false;
    std::string error;
};

namespace {

/// One preview computation. Runs on the pool; reads only its own copies (the
/// bands are shared, immutable, so a job does not copy them).
class PreviewJob : public QRunnable {
public:
    PreviewJob(std::shared_ptr<RasterCalculatorDialog::PreviewState> state,
               std::shared_ptr<const BandImage> bands, std::vector<int> band_map,
               std::string expression, std::string palette)
        : state_(std::move(state)), bands_(std::move(bands)), band_map_(std::move(band_map)),
          expression_(std::move(expression)), palette_(std::move(palette)) {}

    void run() override {
        try {
            // The expression sees the planes the band map selects: B1 is the
            // first mapped band, B2 the second, and so on. An empty map is
            // identity (B1 = band 1).
            std::vector<const GeoRaster<float>*> planes;
            if (band_map_.empty()) {
                planes.reserve(bands_->planes.size());
                for (const GeoRaster<float>& plane : bands_->planes) {
                    planes.push_back(&plane);
                }
            } else {
                planes.reserve(band_map_.size());
                for (const int band : band_map_) {
                    if (band >= 1 && band <= static_cast<int>(bands_->planes.size())) {
                        planes.push_back(&bands_->planes[static_cast<std::size_t>(band - 1)]);
                    } else {
                        planes.push_back(nullptr);
                    }
                }
            }
            const GeoRaster<float> values =
                evaluate_raster_expression(expression_, planes, bands_->grid());
            state_->values = values;
            state_->image = colourise(values, palette_);
            state_->has_range = valid_range(values, &state_->min, &state_->max);
        } catch (const std::exception& error) {
            state_->failed = true;
            state_->error = error.what();
        }
        state_->done = true;
    }

private:
    std::shared_ptr<RasterCalculatorDialog::PreviewState> state_;
    std::shared_ptr<const BandImage> bands_;
    std::vector<int> band_map_;
    std::string expression_;
    std::string palette_;
};

}  // namespace

RasterCalculatorDialog::RasterCalculatorDialog(GuiApp& app, std::int32_t chunk_id, QWidget* parent)
    : QDialog(parent), app_(app), chunk_id_(chunk_id) {
    setObjectName(QStringLiteral("rasterCalculatorDialog"));
    setWindowTitle(tr("Raster Calculator"));
    build_ui();
    poll_timer_ = new QTimer(this);
    poll_timer_->setInterval(30);
    connect(poll_timer_, &QTimer::timeout, this, &RasterCalculatorDialog::poll_preview);
    update_apply_state();
}

RasterCalculatorDialog::~RasterCalculatorDialog() = default;

void RasterCalculatorDialog::build_ui() {
    auto* layout = new QVBoxLayout(this);

    auto* form = new QFormLayout();
    preset_combo_ = new QComboBox(this);
    preset_combo_->setObjectName(QStringLiteral("raster.preset"));
    preset_combo_->addItem(tr("Custom"));
    for (const std::string& name : index_names()) {
        preset_combo_->addItem(QString::fromStdString(name));
    }
    form->addRow(tr("Index preset"), preset_combo_);

    expression_edit_ = new QLineEdit(this);
    expression_edit_->setObjectName(QStringLiteral("raster.expression"));
    expression_edit_->setPlaceholderText(QStringLiteral("(B1 - B2) / (B1 + B2)"));
    form->addRow(tr("Expression"), expression_edit_);

    transform_combo_ = new QComboBox(this);
    transform_combo_->setObjectName(QStringLiteral("raster.transform"));
    transform_combo_->addItem(tr("Index (grey)"), QStringLiteral("index"));
    transform_combo_->addItem(tr("Pseudocolour"), QStringLiteral("pseudocolour"));
    transform_combo_->addItem(tr("False colour"), QStringLiteral("falsecolour"));
    form->addRow(tr("Output"), transform_combo_);

    palette_combo_ = new QComboBox(this);
    palette_combo_->setObjectName(QStringLiteral("raster.palette"));
    for (const std::string& name : elevation::palette_names()) {
        palette_combo_->addItem(QString::fromStdString(name));
    }
    form->addRow(tr("Palette"), palette_combo_);
    layout->addLayout(form);

    auto* bands_group = new QGroupBox(tr("Band mapping"), this);
    auto* bands_form = new QFormLayout(bands_group);
    for (int i = 0; i < 5; ++i) {
        auto* combo = new QComboBox(bands_group);
        combo->setObjectName(QStringLiteral("raster.band.") + QString::fromLatin1(kPhysicalBands[i]));
        for (int band = 1; band <= 8; ++band) {
            combo->addItem(QString::number(band), band);
        }
        combo->setCurrentIndex(default_band_for(kPhysicalBands[i]) - 1);
        band_combos_[i] = combo;
        bands_form->addRow(QString::fromLatin1(kPhysicalBands[i]), combo);
    }
    layout->addWidget(bands_group);

    error_label_ = new QLabel(this);
    error_label_->setObjectName(QStringLiteral("raster.error"));
    error_label_->setWordWrap(true);
    error_label_->setStyleSheet(QStringLiteral("color: #d9534f;"));
    error_label_->setVisible(false);
    layout->addWidget(error_label_);

    preview_label_ = new QLabel(this);
    preview_label_->setObjectName(QStringLiteral("raster.preview"));
    preview_label_->setMinimumSize(320, 240);
    preview_label_->setAlignment(Qt::AlignCenter);
    preview_label_->setStyleSheet(QStringLiteral("background: #202024;"));
    layout->addWidget(preview_label_, 1);

    range_label_ = new QLabel(this);
    range_label_->setObjectName(QStringLiteral("raster.range"));
    layout->addWidget(range_label_);

    buttons_ = new QDialogButtonBox(QDialogButtonBox::Ok | QDialogButtonBox::Cancel, this);
    buttons_->button(QDialogButtonBox::Ok)->setText(tr("Apply"));
    layout->addWidget(buttons_);

    connect(preset_combo_, &QComboBox::currentIndexChanged, this,
            &RasterCalculatorDialog::on_preset_changed);
    connect(expression_edit_, &QLineEdit::textChanged, this,
            &RasterCalculatorDialog::on_expression_edited);
    connect(transform_combo_, &QComboBox::currentIndexChanged, this,
            [this]() { refresh_preview(); });
    connect(palette_combo_, &QComboBox::currentIndexChanged, this,
            [this]() { refresh_preview(); });
    for (QComboBox* combo : band_combos_) {
        connect(combo, &QComboBox::currentIndexChanged, this, [this]() { refresh_preview(); });
    }
    connect(buttons_, &QDialogButtonBox::accepted, this, [this]() { apply(); });
    connect(buttons_, &QDialogButtonBox::rejected, this, &QDialog::reject);
}

void RasterCalculatorDialog::set_bands(BandImage bands) {
    bands_ = std::make_shared<const BandImage>(downsample(bands, kPreviewMax));
    // A band selector past the new band count is clamped to the last band.
    for (QComboBox* combo : band_combos_) {
        if (combo == nullptr) {
            continue;
        }
        const int count = std::max(1, bands_->bands);
        while (static_cast<int>(combo->count()) > count) {
            combo->removeItem(static_cast<int>(combo->count()) - 1);
        }
        while (static_cast<int>(combo->count()) < count) {
            const int next = static_cast<int>(combo->count()) + 1;
            combo->addItem(QString::number(next), next);
        }
    }
    refresh_preview();
}

const BandImage& RasterCalculatorDialog::bands() const {
    static const BandImage kEmpty;
    return bands_ != nullptr ? *bands_ : kEmpty;
}

bool RasterCalculatorDialog::load_bands_from_document() {
    // Read the ortho's RGBA channels as four float planes, downsampled to
    // kPreviewMax on the long side INSIDE the lock, so no full-resolution copy
    // leaves read_document() and the GUI thread never holds a second ortho.
    BandImage loaded = app_.read_document([](const Document& document) {
        BandImage image;
        const Chunk* chunk = document.active_chunk();
        if (chunk == nullptr || chunk->orthomosaics().empty()) {
            return image;
        }
        const Orthomosaic& ortho = chunk->orthomosaic();
        if (ortho.empty()) {
            return image;
        }
        const GeoRaster<std::uint8_t>& ortho_raster = ortho.full_raster();
        const RasterGrid& grid = ortho_raster.grid;
        const int channels = ortho_raster.channels > 0 ? ortho_raster.channels : 1;
        const int long_side = std::max(grid.width, grid.height);
        const int factor = long_side > kPreviewMax ? (long_side + kPreviewMax - 1) / kPreviewMax : 1;
        const int out_w = std::max(1, grid.width / factor);
        const int out_h = std::max(1, grid.height / factor);
        image.bands = channels;
        image.bits = 8;
        image.planes.reserve(static_cast<std::size_t>(channels));
        for (int ch = 0; ch < channels; ++ch) {
            GeoRaster<float> plane;
            plane.grid = grid;
            plane.grid.width = out_w;
            plane.grid.height = out_h;
            plane.grid.pixel_size_x = grid.pixel_size_x * static_cast<double>(factor);
            plane.grid.pixel_size_y = grid.pixel_size_y * static_cast<double>(factor);
            plane.channels = 1;
            plane.data.assign(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h),
                              std::numeric_limits<float>::quiet_NaN());
            for (int row = 0; row < out_h; ++row) {
                for (int col = 0; col < out_w; ++col) {
                    double sum = 0.0;
                    int count = 0;
                    for (int dr = 0; dr < factor; ++dr) {
                        for (int dc = 0; dc < factor; ++dc) {
                            const int sc = col * factor + dc;
                            const int sr = row * factor + dr;
                            if (sc >= grid.width || sr >= grid.height) {
                                continue;
                            }
                            sum += static_cast<double>(ortho_raster.at(sc, sr, ch));
                            ++count;
                        }
                    }
                    if (count > 0) {
                        plane.at(col, row) = static_cast<float>(sum / static_cast<double>(count));
                    }
                }
            }
            image.planes.push_back(std::move(plane));
        }
        return image;
    });
    if (loaded.empty()) {
        return false;
    }
    set_bands(std::move(loaded));
    return true;
}

QString RasterCalculatorDialog::expression() const {
    return expression_edit_ != nullptr ? expression_edit_->text() : QString();
}

void RasterCalculatorDialog::set_expression(const QString& text) {
    if (expression_edit_ != nullptr) {
        expression_edit_->setText(text);
    }
}

bool RasterCalculatorDialog::set_preset(const QString& name) {
    if (preset_combo_ == nullptr) {
        return false;
    }
    if (name.isEmpty() || name == tr("Custom")) {
        preset_combo_->setCurrentIndex(0);
        return true;
    }
    const int index = static_cast<int>(preset_combo_->findText(name, Qt::MatchFixedString));
    if (index < 0) {
        return false;
    }
    preset_combo_->setCurrentIndex(index);
    return true;
}

QString RasterCalculatorDialog::preset() const {
    if (preset_combo_ == nullptr || static_cast<int>(preset_combo_->currentIndex()) <= 0) {
        return QString();
    }
    return preset_combo_->currentText();
}

bool RasterCalculatorDialog::set_band_selection(const QString& physical, int band) {
    for (int i = 0; i < 5; ++i) {
        if (band_combos_[i] == nullptr || physical != QString::fromLatin1(kPhysicalBands[i])) {
            continue;
        }
        const int index = static_cast<int>(band_combos_[i]->findData(band));
        if (index < 0) {
            return false;
        }
        band_combos_[i]->setCurrentIndex(index);
        return true;
    }
    return false;
}

int RasterCalculatorDialog::band_selection(const QString& physical) const {
    for (int i = 0; i < 5; ++i) {
        if (band_combos_[i] != nullptr && physical == QString::fromLatin1(kPhysicalBands[i])) {
            return band_combos_[i]->currentData().toInt();
        }
    }
    return 0;
}

std::vector<std::string> RasterCalculatorDialog::needed_bands() const {
    const QString name = preset();
    if (name.isEmpty()) {
        return {};
    }
    return index_bands(name.toStdString());
}

std::vector<int> RasterCalculatorDialog::band_map() const {
    std::vector<int> map;
    for (const std::string& physical : needed_bands()) {
        map.push_back(band_selection(QString::fromStdString(physical)));
    }
    return map;
}

RasterTransformType RasterCalculatorDialog::transform() const {
    if (transform_combo_ == nullptr) {
        return RasterTransformType::Index;
    }
    const QString kind = transform_combo_->currentData().toString();
    if (kind == QStringLiteral("pseudocolour")) {
        return RasterTransformType::Pseudocolour;
    }
    if (kind == QStringLiteral("falsecolour")) {
        return RasterTransformType::FalseColour;
    }
    return RasterTransformType::Index;
}

void RasterCalculatorDialog::set_transform(RasterTransformType type) {
    if (transform_combo_ == nullptr) {
        return;
    }
    const char* name = raster_transform_name(type);
    const int index = static_cast<int>(transform_combo_->findData(QString::fromLatin1(name)));
    if (index >= 0) {
        transform_combo_->setCurrentIndex(index);
    }
}

QString RasterCalculatorDialog::palette() const {
    return palette_combo_ != nullptr ? palette_combo_->currentText() : QStringLiteral("viridis");
}

void RasterCalculatorDialog::set_palette(const QString& name) {
    if (palette_combo_ == nullptr) {
        return;
    }
    const int index = static_cast<int>(palette_combo_->findText(name, Qt::MatchFixedString));
    if (index >= 0) {
        palette_combo_->setCurrentIndex(index);
    }
}

void RasterCalculatorDialog::on_preset_changed() {
    const QString name = preset();
    if (!name.isEmpty()) {
        try {
            set_expression(QString::fromStdString(index_expression(name.toStdString())));
        } catch (const std::exception&) {
            // An unknown preset leaves the expression alone.
        }
        // Point each physical band the preset names at its default source band.
        for (const std::string& physical : needed_bands()) {
            set_band_selection(QString::fromStdString(physical), default_band_for(physical));
        }
    }
    refresh_preview();
}

void RasterCalculatorDialog::on_expression_edited() {
    // A hand edit leaves the preset label on "Custom" unless it still matches.
    refresh_preview();
}

void RasterCalculatorDialog::refresh_preview() {
    if (bands_ == nullptr || bands_->empty()) {
        preview_ = RasterPreview{};
        if (preview_label_ != nullptr) {
            preview_label_->setText(tr("No bands to preview."));
        }
        update_apply_state();
        return;
    }
    const std::string text = expression().toStdString();
    // Parse on the GUI thread so a syntax error is reported at once, with its
    // position, and Apply is disabled before any work is queued.
    try {
        RasterExpression parsed(text);
        (void)parsed;
    } catch (const ValueError& error) {
        const QString message = QString::fromUtf8(error.what());
        error_text_ = message;
        error_label_->setText(message);
        error_label_->setVisible(true);
        update_apply_state();
        return;
    } catch (const std::exception& error) {
        error_text_ = QString::fromUtf8(error.what());
        error_label_->setText(error_text_);
        error_label_->setVisible(true);
        update_apply_state();
        return;
    }
    error_text_.clear();
    error_label_->clear();
    error_label_->setVisible(false);

    ++generation_;
    auto state = std::make_shared<PreviewState>();
    state->generation = generation_;
    state_ = state;
    auto* job = new PreviewJob(state, bands_, band_map(), text, palette().toStdString());
    job->setAutoDelete(true);
    QThreadPool::globalInstance()->start(job);
    if (poll_timer_ != nullptr && !poll_timer_->isActive()) {
        poll_timer_->start();
    }
    update_apply_state();
}

void RasterCalculatorDialog::poll_preview() {
    if (state_ == nullptr || !state_->done.load()) {
        return;
    }
    apply_preview(*state_);
    state_.reset();
    if (poll_timer_ != nullptr) {
        poll_timer_->stop();
    }
}

void RasterCalculatorDialog::apply_preview(PreviewState& state) {
    if (state.generation != generation_) {
        return;  // a newer preview superseded this one
    }
    if (state.failed) {
        error_text_ = QString::fromUtf8(state.error.c_str());
        error_label_->setText(error_text_);
        error_label_->setVisible(true);
        update_apply_state();
        return;
    }
    preview_.values = std::move(state.values);
    preview_.image = state.image;
    preview_.min = state.min;
    preview_.max = state.max;
    preview_.has_range = state.has_range;
    if (preview_label_ != nullptr) {
        if (preview_.image.isNull()) {
            preview_label_->setText(tr("No preview."));
        } else {
            preview_label_->setPixmap(QPixmap::fromImage(preview_.image).scaled(
                preview_label_->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
        }
    }
    if (range_label_ != nullptr) {
        if (preview_.has_range) {
            range_label_->setText(tr("Range: %1 .. %2")
                                      .arg(preview_.min, 0, 'g', 6)
                                      .arg(preview_.max, 0, 'g', 6));
        } else {
            range_label_->setText(tr("Range: no valid cells"));
        }
    }
    update_apply_state();
}

bool RasterCalculatorDialog::wait_for_preview(int timeout_ms) {
    if (state_ == nullptr) {
        return true;
    }
    const int step = 10;
    for (int waited = 0; waited < timeout_ms; waited += step) {
        if (state_->done.load()) {
            poll_preview();
            return true;
        }
        QThreadPool::globalInstance()->waitForDone(step);
    }
    return state_ == nullptr;
}

bool RasterCalculatorDialog::preview_ready() const {
    return !preview_.values.empty();
}

double RasterCalculatorDialog::preview_value(int col, int row) const {
    if (preview_.values.empty() || !preview_.values.grid.contains_pixel(col, row)) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return static_cast<double>(preview_.values.at(col, row));
}

int RasterCalculatorDialog::preview_width() const {
    return preview_.values.empty() ? 0 : preview_.values.grid.width;
}

int RasterCalculatorDialog::preview_height() const {
    return preview_.values.empty() ? 0 : preview_.values.grid.height;
}

QString RasterCalculatorDialog::error_text() const {
    return error_text_;
}

int RasterCalculatorDialog::error_position() const {
    const QString text = error_text();
    if (text.isEmpty()) {
        return -1;
    }
    // The engine reports "... at position N"; pull N out for the caller.
    const qsizetype marker = text.lastIndexOf(QStringLiteral("position "));
    if (marker < 0) {
        return -1;
    }
    bool ok = false;
    const int value = text.mid(marker + 9).trimmed().toInt(&ok);
    return ok ? value : -1;
}

bool RasterCalculatorDialog::can_apply() const {
    if (chunk_id_ < 0 || bands_ == nullptr || bands_->empty()) {
        return false;
    }
    if (!error_text().isEmpty()) {
        return false;
    }
    try {
        RasterExpression parsed(expression().toStdString());
        (void)parsed;
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

void RasterCalculatorDialog::update_apply_state() {
    if (buttons_ == nullptr) {
        return;
    }
    QPushButton* ok = buttons_->button(QDialogButtonBox::Ok);
    if (ok != nullptr) {
        ok->setEnabled(can_apply());
    }
}

QPushButton* RasterCalculatorDialog::apply_button() const {
    return buttons_ != nullptr ? buttons_->button(QDialogButtonBox::Ok) : nullptr;
}

Params RasterCalculatorDialog::params() const {
    // Build the schema from the task so the keys match exactly.
    const TaskEntry* entry = builtin_registry().find("TransformRaster");
    if (entry == nullptr) {
        throw Error("TransformRaster is not registered");
    }
    Params params = make_params(*entry);
    params.set("raster_type", ParamValue{std::string("orthomosaic")});
    params.set("transform", ParamValue{std::string(raster_transform_name(transform()))});
    params.set("expression", ParamValue{expression().toStdString()});
    params.set("index_name", ParamValue{preset().toStdString()});
    // The band map is a comma-separated list of 1-based source bands.
    std::string map_text;
    for (const int band : band_map()) {
        if (!map_text.empty()) {
            map_text += ",";
        }
        map_text += std::to_string(band);
    }
    params.set("band_map", ParamValue{map_text});
    params.set("palette", ParamValue{palette().toStdString()});
    return params;
}

bool RasterCalculatorDialog::apply() {
    if (!can_apply()) {
        return false;
    }
    try {
        app_.jobs().submit("TransformRaster", params(), chunk_id_);
    } catch (const std::exception& error) {
        error_text_ = QString::fromUtf8(error.what());
        error_label_->setText(error_text_);
        error_label_->setVisible(true);
        return false;
    }
    accept();
    return true;
}

}  // namespace alphashape::gui
