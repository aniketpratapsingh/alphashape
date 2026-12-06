#pragma once

// ComponentsDialog: the camera components a hierarchical alignment recorded for a chunk.
//
// A component is a set of cameras the alignment could solve but could not tie to the main block
// through shared tracks. The dialog lists them (id, label, cameras, whether the poses were
// written to the chunk) and carries a Merge button. The engine has no operation that merges
// components yet, so the button is disabled and its tooltip says so; `set_merge_handler` lets
// a future engine call enable it without changing the dialog. The dialog works on a copy of
// the components and never holds a Chunk.

#include <cstdint>
#include <functional>
#include <vector>

#include <QDialog>
#include <QString>

#include "common/core/groups.hpp"

class QLabel;
class QPushButton;
class QTableWidget;

namespace alphashape::gui {

class ComponentsDialog : public QDialog {
    Q_OBJECT

public:
    explicit ComponentsDialog(std::vector<Component> components, QWidget* parent = nullptr);

    QTableWidget* table() const { return table_; }
    QPushButton* merge_button() const { return merge_button_; }
    QLabel* summary_label() const { return summary_label_; }

    int component_count() const;

    /// The text of the Merge button's tooltip while merging is unavailable.
    static QString merge_unavailable_reason();

    /// Install the merge operation. With a handler the button is enabled whenever the selection
    /// holds an unplaced component; it is called with the ids of the selected components.
    using MergeHandler = std::function<void(const std::vector<std::int32_t>& component_ids)>;
    void set_merge_handler(MergeHandler handler);

    /// Ids of the components selected in the table, ascending.
    std::vector<std::int32_t> selected_component_ids() const;

private:
    void update_merge_state();

    std::vector<Component> components_;
    QLabel* summary_label_ = nullptr;
    QTableWidget* table_ = nullptr;
    QPushButton* merge_button_ = nullptr;
    MergeHandler merge_handler_;
};

}  // namespace alphashape::gui
