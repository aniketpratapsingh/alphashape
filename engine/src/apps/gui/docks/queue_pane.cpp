#include "apps/gui/docks/queue_pane.hpp"

#include <QAbstractItemView>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QItemSelectionModel>
#include <QPushButton>
#include <QTableView>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"

namespace alphashape::gui {

QueuePane::QueuePane(GuiApp& app, QWidget* parent) : QWidget(parent), app_(app) {
    setObjectName(QStringLiteral("pane.queue"));
    model_ = new JobQueueModel(app, this);

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(4, 4, 4, 4);

    table_ = new QTableView(this);
    table_->setObjectName(QStringLiteral("queue.table"));
    table_->setModel(model_);
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setAlternatingRowColors(true);
    table_->verticalHeader()->hide();
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);
    table_->horizontalHeader()->setSectionResizeMode(JobQueueModel::StatusColumn,
                                                     QHeaderView::Stretch);
    table_->setAccessibleName(tr("Job queue"));
    layout->addWidget(table_, 1);

    auto* buttons = new QHBoxLayout();
    cancel_ = new QPushButton(tr("Cancel"), this);
    cancel_->setObjectName(QStringLiteral("queue.cancel"));
    cancel_->setToolTip(tr("Stop the selected job."));
    retry_ = new QPushButton(tr("Retry with lower settings..."), this);
    retry_->setObjectName(QStringLiteral("queue.retry"));
    retry_->setToolTip(tr("Open the task's settings with out-of-core processing switched on, "
                          "for a job that ran out of memory."));
    resume_ = new QPushButton(tr("Resume"), this);
    resume_->setObjectName(QStringLiteral("queue.resume"));
    resume_->setToolTip(tr("Continue a cancelled job from the work it had finished, with the "
                           "same settings."));
    buttons->addWidget(cancel_);
    buttons->addWidget(resume_);
    buttons->addWidget(retry_);
    buttons->addStretch(1);
    layout->addLayout(buttons);

    connect(table_->selectionModel(), &QItemSelectionModel::selectionChanged, this,
            [this]() { update_buttons(); });
    connect(model_, &QAbstractItemModel::dataChanged, this, [this]() { update_buttons(); });
    connect(model_, &QAbstractItemModel::rowsInserted, this, [this]() { update_buttons(); });
    connect(cancel_, &QPushButton::clicked, this, [this]() {
        const quint64 id = selected_job();
        if (id != 0) {
            app_.jobs().cancel(id);
        }
    });
    connect(retry_, &QPushButton::clicked, this, [this]() { retry_selected(); });
    connect(resume_, &QPushButton::clicked, this, [this]() { resume_selected(); });
    update_buttons();
}

quint64 QueuePane::selected_job() const {
    const QModelIndexList rows = table_->selectionModel()->selectedRows();
    if (rows.isEmpty()) {
        return 0;
    }
    return model_->data(rows.first(), JobQueueModel::JobIdRole).toULongLong();
}

bool QueuePane::select_job(quint64 id) {
    const int row = model_->row_of(id);
    if (row < 0) {
        return false;
    }
    table_->selectRow(row);
    return true;
}

bool QueuePane::retry_selected() {
    const quint64 id = selected_job();
    const std::optional<JobManager::Job> job = app_.jobs().job(id);
    if (id == 0 || !job || !job->budget_exceeded) {
        return false;
    }
    Q_EMIT retry_requested(id);
    return true;
}

quint64 QueuePane::resume_selected() {
    const quint64 id = selected_job();
    if (id == 0) {
        return 0;
    }
    return app_.jobs().resume(id);
}

void QueuePane::update_buttons() {
    const quint64 id = selected_job();
    const std::optional<JobManager::Job> job =
        id != 0 ? app_.jobs().job(id) : std::optional<JobManager::Job>();
    const bool active = job && (job->state == JobManager::State::Pending ||
                                job->state == JobManager::State::Running);
    cancel_->setEnabled(active);
    retry_->setEnabled(job && job->budget_exceeded);
    resume_->setEnabled(id != 0 && app_.jobs().can_resume(id));
}

}  // namespace alphashape::gui
