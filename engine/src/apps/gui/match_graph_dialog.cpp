#include "apps/gui/match_graph_dialog.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <QAbstractItemView>
#include <QDialogButtonBox>
#include <QHeaderView>
#include <QLabel>
#include <QListWidget>
#include <QMouseEvent>
#include <QPainter>
#include <QPen>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>
#include <QWidget>

namespace alphashape::gui {

namespace {

/// A table cell that sorts by a number rather than by its text.
QTableWidgetItem* numeric_item(std::size_t value) {
    auto* item = new QTableWidgetItem();
    item->setData(Qt::DisplayRole, static_cast<qulonglong>(value));
    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    item->setFlags(item->flags() & ~Qt::ItemIsEditable);
    return item;
}

QTableWidgetItem* text_item(const QString& text, std::int32_t camera_id) {
    auto* item = new QTableWidgetItem(text);
    item->setData(Qt::UserRole, camera_id);
    item->setFlags(item->flags() & ~Qt::ItemIsEditable);
    return item;
}

qulonglong count(std::size_t value) { return static_cast<qulonglong>(value); }

/// The widget that draws the force-directed layout and turns a click into a camera selection.
/// The layout fills the widget's square, so a node's position maps straight to a pixel.
class MatchGraphCanvas : public QWidget {
public:
    MatchGraphCanvas(const MatchGraphLayout* layout, QWidget* parent)
        : QWidget(parent), layout_(layout) {
        setObjectName(QStringLiteral("matchgraph.canvas"));
        setMinimumSize(240, 240);
        setMouseTracking(true);
    }

    /// The camera under `point` (widget coordinates), or -1. A node is hit within a small
    /// radius, so a click near a dot selects it.
    std::int32_t camera_at(const QPointF& point) const {
        if (layout_ == nullptr || layout_->empty()) {
            return -1;
        }
        const QRectF area = square();
        std::int32_t best = -1;
        double best_distance = kHitRadius * kHitRadius;
        for (const MatchGraphNode& node : layout_->nodes()) {
            const QPointF centre = area.topLeft() +
                                   QPointF(node.position.x() * area.width(),
                                           node.position.y() * area.height());
            const double dx = centre.x() - point.x();
            const double dy = centre.y() - point.y();
            const double distance = dx * dx + dy * dy;
            if (distance <= best_distance) {
                best_distance = distance;
                best = node.camera_id;
            }
        }
        return best;
    }

    std::int32_t selected() const { return selected_; }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing, true);
        painter.fillRect(rect(), QColor(24, 24, 28));
        if (layout_ == nullptr || layout_->empty()) {
            return;
        }
        const QRectF area = square();
        const auto to_pixel = [&area](const QPointF& position) {
            return area.topLeft() + QPointF(position.x() * area.width(),
                                            position.y() * area.height());
        };
        // Edges first, so the nodes sit on top. A heavier edge is drawn brighter.
        std::size_t max_weight = 1;
        for (const MatchGraphLink& link : layout_->links()) {
            max_weight = std::max(max_weight, link.weight);
        }
        for (const MatchGraphLink& link : layout_->links()) {
            const double t = static_cast<double>(link.weight) / static_cast<double>(max_weight);
            const int alpha = 60 + static_cast<int>(std::lround(150.0 * t));
            painter.setPen(QPen(QColor(120, 160, 220, alpha), 1.0 + 2.0 * t));
            painter.drawLine(to_pixel(link.a), to_pixel(link.b));
        }
        for (const MatchGraphNode& node : layout_->nodes()) {
            const QPointF centre = to_pixel(node.position);
            const bool chosen = node.camera_id == selected_;
            painter.setPen(Qt::NoPen);
            painter.setBrush(chosen ? QColor(255, 200, 90) : QColor(200, 210, 230));
            painter.drawEllipse(centre, chosen ? 6.0 : 4.0, chosen ? 6.0 : 4.0);
        }
    }

    void mousePressEvent(QMouseEvent* event) override {
        const std::int32_t hit = camera_at(event->position());
        if (hit >= 0) {
            selected_ = hit;
            update();
        }
        QWidget::mousePressEvent(event);
    }

private:
    /// The square the layout is drawn into, centred in the widget.
    QRectF square() const {
        const double side = static_cast<double>(std::min(width(), height()));
        return QRectF((static_cast<double>(width()) - side) / 2.0,
                      (static_cast<double>(height()) - side) / 2.0, side, side);
    }

    static constexpr double kHitRadius = 12.0;
    const MatchGraphLayout* layout_ = nullptr;
    std::int32_t selected_ = -1;
};

}  // namespace

MatchGraphDialog::MatchGraphDialog(const match::MatchGraph& graph,
                                   const std::map<std::int32_t, QString>& labels, QWidget* parent)
    : QDialog(parent), labels_(labels), layout_(MatchGraphLayout::compute(graph)) {
    setObjectName(QStringLiteral("dialog.match_graph"));
    setWindowTitle(tr("Matching Graph"));
    resize(560, 640);

    const std::vector<match::MatchGraphComponent> components = graph.components();
    auto* root = new QVBoxLayout(this);

    summary_label_ = new QLabel(this);
    summary_label_->setObjectName(QStringLiteral("matchgraph.summary"));
    summary_label_->setWordWrap(true);
    summary_label_->setText(tr("%1 cameras, %2 connected pairs, %3 component(s)")
                                .arg(count(graph.cameras().size()))
                                .arg(count(graph.edges().size()))
                                .arg(count(components.size())));
    root->addWidget(summary_label_);

    // The force-directed layout: cameras as dots, edges weighted by match count. A click selects
    // the camera under the pointer (click-through to the edge table's rows).
    auto* canvas = new MatchGraphCanvas(&layout_, this);
    layout_widget_ = canvas;
    root->addWidget(canvas, 3);

    edge_table_ = new QTableWidget(static_cast<int>(graph.edges().size()), 3, this);
    edge_table_->setObjectName(QStringLiteral("matchgraph.edges"));
    edge_table_->setHorizontalHeaderLabels({tr("Camera A"), tr("Camera B"), tr("Matches")});
    edge_table_->verticalHeader()->setVisible(false);
    edge_table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    edge_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    edge_table_->horizontalHeader()->setStretchLastSection(true);
    int row = 0;
    for (const match::MatchGraphEdge& edge : graph.edges()) {
        edge_table_->setItem(row, 0, text_item(camera_text(edge.camera_a), edge.camera_a));
        edge_table_->setItem(row, 1, text_item(camera_text(edge.camera_b), edge.camera_b));
        edge_table_->setItem(row, 2, numeric_item(edge.matches));
        ++row;
    }
    edge_table_->setSortingEnabled(true);
    root->addWidget(edge_table_, 3);

    root->addWidget(new QLabel(tr("Components (largest first)"), this));
    component_list_ = new QListWidget(this);
    component_list_->setObjectName(QStringLiteral("matchgraph.components"));
    int number = 1;
    for (const match::MatchGraphComponent& component : components) {
        component_list_->addItem(tr("Component %1: %2 camera(s), %3 pair(s), %4 matches")
                                     .arg(number)
                                     .arg(count(component.cameras.size()))
                                     .arg(count(component.edges))
                                     .arg(count(component.weight)));
        ++number;
    }
    root->addWidget(component_list_, 2);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    buttons->setObjectName(QStringLiteral("matchgraph.buttons"));
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    root->addWidget(buttons);
}

std::int32_t MatchGraphDialog::camera_at(const QPointF& point) const {
    const auto* canvas = static_cast<const MatchGraphCanvas*>(layout_widget_);
    return canvas == nullptr ? -1 : canvas->camera_at(point);
}

int MatchGraphDialog::edge_count() const { return edge_table_->rowCount(); }

int MatchGraphDialog::component_count() const { return component_list_->count(); }

std::int32_t MatchGraphDialog::selected_camera() const {
    const auto* canvas = static_cast<const MatchGraphCanvas*>(layout_widget_);
    return canvas == nullptr ? -1 : canvas->selected();
}

QString MatchGraphDialog::camera_text(std::int32_t camera_id) const {
    const auto found = labels_.find(camera_id);
    if (found != labels_.end() && !found->second.isEmpty()) {
        return found->second;
    }
    return tr("Camera %1").arg(camera_id);
}

}  // namespace alphashape::gui
