#include "apps/gui/match_graph_dialog.hpp"

#include <QAbstractItemView>
#include <QDialogButtonBox>
#include <QHeaderView>
#include <QLabel>
#include <QListWidget>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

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

}  // namespace

MatchGraphDialog::MatchGraphDialog(const match::MatchGraph& graph,
                                   const std::map<std::int32_t, QString>& labels, QWidget* parent)
    : QDialog(parent), labels_(labels) {
    setObjectName(QStringLiteral("dialog.match_graph"));
    setWindowTitle(tr("Matching Graph"));
    resize(560, 520);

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

int MatchGraphDialog::edge_count() const { return edge_table_->rowCount(); }

int MatchGraphDialog::component_count() const { return component_list_->count(); }

QString MatchGraphDialog::camera_text(std::int32_t camera_id) const {
    const auto found = labels_.find(camera_id);
    if (found != labels_.end() && !found->second.isEmpty()) {
        return found->second;
    }
    return tr("Camera %1").arg(camera_id);
}

}  // namespace alphashape::gui
