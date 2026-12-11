#pragma once

// MatchGraphDialog: the matching graph of a chunk as two read-only views.
//
// The edge table lists every pair of cameras that share verified matches (camera A, camera B,
// match count); the component list shows the islands the cameras fall into, largest first,
// because cameras in different islands cannot be registered to each other. The dialog works on
// a copy of the graph and the camera labels, so it never holds a Chunk across its exec().

#include <cstdint>
#include <map>

#include <QDialog>
#include <QPointF>
#include <QString>

#include "apps/gui/match_graph_layout.hpp"
#include "common/algorithm/match/match_graph.hpp"

class QLabel;
class QListWidget;
class QTableWidget;
class QWidget;

namespace alphashape::gui {

class MatchGraphDialog : public QDialog {
    Q_OBJECT

public:
    /// `labels` maps camera id to the label shown for it; a camera without an entry is shown as
    /// "Camera <id>".
    MatchGraphDialog(const match::MatchGraph& graph,
                     const std::map<std::int32_t, QString>& labels, QWidget* parent = nullptr);

    QTableWidget* edge_table() const { return edge_table_; }
    QListWidget* component_list() const { return component_list_; }
    QLabel* summary_label() const { return summary_label_; }

    /// Number of rows of the edge table.
    int edge_count() const;
    /// Number of entries of the component list.
    int component_count() const;

    /// The label a camera is shown under.
    QString camera_text(std::int32_t camera_id) const;

    /// The force-directed layout the graph is drawn with.
    const MatchGraphLayout& layout() const { return layout_; }
    /// The camera under a point in the layout widget, or -1. `point` is in the widget's
    /// coordinates; the layout fills the widget's square.
    std::int32_t camera_at(const QPointF& point) const;
    /// The camera the user last clicked in the layout, or -1.
    std::int32_t selected_camera() const;
    /// The layout widget (a test hook: it draws the graph and handles the click-through).
    QWidget* layout_widget() const { return layout_widget_; }

private:
    std::map<std::int32_t, QString> labels_;
    MatchGraphLayout layout_;
    QLabel* summary_label_ = nullptr;
    QTableWidget* edge_table_ = nullptr;
    QListWidget* component_list_ = nullptr;
    QWidget* layout_widget_ = nullptr;
};

}  // namespace alphashape::gui
