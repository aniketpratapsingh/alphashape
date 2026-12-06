#include "apps/gui/components_dialog.hpp"

#include <algorithm>
#include <utility>

#include <QAbstractItemView>
#include <QDialogButtonBox>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QLabel>
#include <QPushButton>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

namespace alphashape::gui {

namespace {

QTableWidgetItem* number_item(qulonglong value) {
    auto* item = new QTableWidgetItem();
    item->setData(Qt::DisplayRole, value);
    item->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
    item->setFlags(item->flags() & ~Qt::ItemIsEditable);
    return item;
}

QTableWidgetItem* label_item(const QString& text) {
    auto* item = new QTableWidgetItem(text);
    item->setFlags(item->flags() & ~Qt::ItemIsEditable);
    return item;
}

}  // namespace

QString ComponentsDialog::merge_unavailable_reason() {
    return tr("Merging components is not available yet: the engine has no operation that joins "
              "separate camera components.");
}

ComponentsDialog::ComponentsDialog(std::vector<Component> components, QWidget* parent)
    : QDialog(parent), components_(std::move(components)) {
    setObjectName(QStringLiteral("dialog.components"));
    setWindowTitle(tr("Components"));
    resize(520, 360);

    auto* root = new QVBoxLayout(this);
    summary_label_ = new QLabel(this);
    summary_label_->setObjectName(QStringLiteral("components.summary"));
    summary_label_->setWordWrap(true);
    summary_label_->setText(tr("%1 component(s)").arg(components_.size()));
    root->addWidget(summary_label_);

    table_ = new QTableWidget(static_cast<int>(components_.size()), 4, this);
    table_->setObjectName(QStringLiteral("components.table"));
    table_->setHorizontalHeaderLabels({tr("Id"), tr("Label"), tr("Cameras"), tr("Placed")});
    table_->verticalHeader()->setVisible(false);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::ExtendedSelection);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->horizontalHeader()->setStretchLastSection(true);
    int row = 0;
    for (const Component& component : components_) {
        table_->setItem(row, 0, number_item(static_cast<qulonglong>(component.id)));
        table_->setItem(row, 1, label_item(QString::fromStdString(component.label)));
        table_->setItem(row, 2, number_item(static_cast<qulonglong>(component.camera_ids.size())));
        table_->setItem(row, 3, label_item(component.placed ? tr("Yes") : tr("No")));
        ++row;
    }
    root->addWidget(table_, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    buttons->setObjectName(QStringLiteral("components.buttons"));
    merge_button_ = buttons->addButton(tr("&Merge"), QDialogButtonBox::ActionRole);
    merge_button_->setObjectName(QStringLiteral("components.merge"));
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(merge_button_, &QPushButton::clicked, this, [this]() {
        if (merge_handler_) {
            merge_handler_(selected_component_ids());
        }
    });
    connect(table_->selectionModel(), &QItemSelectionModel::selectionChanged, this,
            [this]() { update_merge_state(); });
    root->addWidget(buttons);
    update_merge_state();
}

int ComponentsDialog::component_count() const { return table_->rowCount(); }

void ComponentsDialog::set_merge_handler(MergeHandler handler) {
    merge_handler_ = std::move(handler);
    update_merge_state();
}

std::vector<std::int32_t> ComponentsDialog::selected_component_ids() const {
    std::vector<std::int32_t> ids;
    const QModelIndexList rows = table_->selectionModel()->selectedRows(0);
    for (const QModelIndex& index : rows) {
        ids.push_back(static_cast<std::int32_t>(index.data(Qt::DisplayRole).toInt()));
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

void ComponentsDialog::update_merge_state() {
    if (!merge_handler_) {
        merge_button_->setEnabled(false);
        merge_button_->setToolTip(merge_unavailable_reason());
        return;
    }
    bool any_unplaced = false;
    for (const std::int32_t id : selected_component_ids()) {
        for (const Component& component : components_) {
            if (component.id == id && !component.placed) {
                any_unplaced = true;
            }
        }
    }
    merge_button_->setEnabled(any_unplaced);
    merge_button_->setToolTip(any_unplaced ? QString()
                                           : tr("Select a component that is not placed yet."));
}

}  // namespace alphashape::gui
