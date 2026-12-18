#pragma once

// QueuePane: the Queue dock. The job queue as a table (task, state, progress, RAM, scratch,
// status; see JobQueueModel), with three actions for the selected job:
//
//   Cancel                         asks the job to stop (a pending one is dropped).
//   Resume                         for a cancelled job whose task can continue where it stopped
//                                  (it declares a `resume` parameter): queues it again with
//                                  resume on and the same settings. A failed job keeps Retry.
//   Retry with lower settings      for a job that failed on the memory budget: the window opens
//                                  the task's dialog with the job's settings and the task's
//                                  out-of-core switch turned on. The pane only announces the
//                                  request; the window owns the dialog.

#include <QWidget>

#include "apps/gui/jobs/queue_model.hpp"

class QPushButton;
class QTableView;

namespace alphashape::gui {

class GuiApp;

class QueuePane : public QWidget {
    Q_OBJECT

public:
    explicit QueuePane(GuiApp& app, QWidget* parent = nullptr);

    JobQueueModel* model() const { return model_; }
    QTableView* table() const { return table_; }
    QPushButton* cancel_button() const { return cancel_; }
    QPushButton* retry_button() const { return retry_; }
    QPushButton* resume_button() const { return resume_; }

    /// The job in the selected row, or 0.
    quint64 selected_job() const;
    /// Select the row of `id`. False when the job is not in the table.
    bool select_job(quint64 id);
    /// Announce a retry for the selected job when it failed on the memory budget. False
    /// otherwise.
    bool retry_selected();
    /// Queue the selected job again with resume on. Returns the new job's id, or 0 when the
    /// selected job cannot be resumed.
    quint64 resume_selected();

Q_SIGNALS:
    /// The user asked to retry job `id` with lower memory settings.
    void retry_requested(quint64 id);

private:
    void update_buttons();

    GuiApp& app_;
    JobQueueModel* model_ = nullptr;
    QTableView* table_ = nullptr;
    QPushButton* cancel_ = nullptr;
    QPushButton* retry_ = nullptr;
    QPushButton* resume_ = nullptr;
};

}  // namespace alphashape::gui
