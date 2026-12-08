#pragma once

// UV view: a 2-D overlay of the model's texture layout, drawn in a corner of the viewport.
//
// Three layers, so the drawing is testable without a window or a GPU:
//   * UvLayout / extract_uv_layout() - pure data: the UV triangles, the chart boundary edges and
//     the layout statistics (compute_uv_stats) for one mesh. No Qt.
//   * paint_uv_page() / render_uv_page() - QPainter drawing of one page (chart outlines, fill,
//     optional texel-density heat map) into a QImage; no widget, no RHI.
//   * UvView - the QWidget the viewport shows, with the statistics readout.
//
// The overlay follows the mesh convention of model/mesh/mesh.hpp: v = 0 is the first image row,
// so a point (u, v) is drawn at (u * side, v * side) with y growing downward.

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <QColor>
#include <QImage>
#include <QRectF>
#include <QString>
#include <QWidget>

#include <Eigen/Core>

#include "common/algorithm/texture/uv_stats.hpp"

QT_BEGIN_NAMESPACE
class QMouseEvent;
class QPaintEvent;
class QPainter;
QT_END_NAMESPACE

namespace alphashape {

struct Mesh;

}  // namespace alphashape

namespace alphashape::gui {

/// One UV triangle of the layout.
struct UvTriangle {
    std::array<Eigen::Vector2f, 3> uv;
    std::int32_t page = 0;
    /// Texels per world unit (the square root of texel area over surface area); 0 when the
    /// triangle or its surface is degenerate.
    float density = 0.0F;
};

/// A chart boundary: an edge used by exactly one face of its page.
struct UvEdge {
    std::array<Eigen::Vector2f, 2> uv;
    std::int32_t page = 0;
};

struct UvLayout {
    std::vector<UvTriangle> triangles;
    std::vector<UvEdge> boundary;
    int page_count = 0;
    /// Page side in texels used for the density figures.
    int texture_size = 0;
    /// Density range over the non-degenerate triangles (min == max == 0 when there are none).
    float density_min = 0.0F;
    float density_max = 0.0F;
    texturing::UvStats stats;

    bool empty() const { return triangles.empty(); }
};

/// Extract the layout of `mesh`. `texture_size` is the page side in texels (the size of the
/// baked page; the density figures scale with it). A mesh without a UV layout yields an empty
/// layout whose stats count every face as degenerate. Never throws.
UvLayout extract_uv_layout(const Mesh& mesh, int texture_size);

struct UvOverlayOptions {
    /// Colour the charts by texel density (blue = sparse, red = dense) instead of flat.
    bool heat_map = true;
    QColor background = QColor(20, 26, 30);
    QColor frame = QColor(90, 104, 112);
    QColor chart = QColor(54, 189, 175);
    QColor outline = QColor(235, 240, 242);
    /// At most this many triangles are filled (a stride sample); the outlines are always drawn.
    std::size_t max_filled_triangles = 200000;
};

/// What a paint pass drew; the tests assert on it.
struct UvPaintStats {
    std::size_t triangles_filled = 0;
    std::size_t edges_drawn = 0;
};

/// Draw `page` of `layout` into `square` (device pixels): background, charts, boundary edges,
/// frame. Pages the layout does not have draw an empty frame.
UvPaintStats paint_uv_page(QPainter& painter, const QRectF& square, const UvLayout& layout,
                           int page, const UvOverlayOptions& options);

/// The same into a fresh `side` x `side` ARGB image.
QImage render_uv_page(const UvLayout& layout, int page, int side,
                      const UvOverlayOptions& options = {}, UvPaintStats* stats = nullptr);

/// Colour of a density in [min, max] (log scale): blue -> green -> yellow -> red.
QColor uv_density_colour(float density, float density_min, float density_max);

/// The statistics readout of `page`: faces, fill ratio, overlap, texel density, and a warning
/// line when charts overlap or faces are degenerate.
QString uv_readout(const UvLayout& layout, int page);

class UvView : public QWidget {
    Q_OBJECT

public:
    explicit UvView(QWidget* parent = nullptr);

    /// Show `layout` (shared, so the viewport and the view hold one copy). A null layout clears.
    void set_layout(std::shared_ptr<const UvLayout> layout);
    const UvLayout* layout() const { return layout_.get(); }

    /// The page shown; clamped into the layout's pages.
    void set_page(int page);
    int page() const { return page_; }

    void set_heat_map(bool on);
    bool heat_map() const { return options_.heat_map; }

    /// The readout of the shown page ("" without a layout).
    QString readout() const;

    /// The pixels of the chart square as drawn (what paintEvent draws, minus the text).
    QImage render_chart(int side) const;

    static constexpr int kChartSide = 220;

Q_SIGNALS:
    void page_changed(int page);

protected:
    void paintEvent(QPaintEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;

private:
    void update_size();

    std::shared_ptr<const UvLayout> layout_;
    UvOverlayOptions options_;
    int page_ = 0;
};

}  // namespace alphashape::gui
