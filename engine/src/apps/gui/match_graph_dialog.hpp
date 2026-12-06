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
#include <QString>

#include "common/algorithm/match/match_graph.hpp"

class QLabel;
class QListWidget;
class QTableWidget;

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

private:
    std::map<std::int32_t, QString> labels_;
    QLabel* summary_label_ = nullptr;
    QTableWidget* edge_table_ = nullptr;
    QListWidget* component_list_ = nullptr;
};

}  // namespace alphashape::gui
