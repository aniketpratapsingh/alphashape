#pragma once

// JobQueueModel: the job queue as a table, with the memory and scratch columns.
//
// One row per job the JobManager remembers. Besides the task, state and progress it shows
//
//   RAM      for the running job, how far this process's resident set has grown since the job
//            started, next to the estimate made at its start and how that estimate was formed
//            ("measured" from earlier runs of the task, or the cold model); a finished job keeps
//            its peak growth. When the task's own rule would take its out-of-core path under the
//            current budget the cell says so.
//   Scratch  the bytes in the scratch directories the job created.
//   Status   the stage while it runs, the failure text when it failed. A job that failed on the
//            memory budget reads "memory budget exceeded: need X GB, budget Y GB".
//
// Sampling is one pass over the running row, driven by one QTimer at about 1 Hz (not a thread per
// row). The resident-set figure is the same platform reading the engine's RssSampler takes. The
// scratch walk can touch many files, so it never runs on the GUI thread: it is handed to the
// global thread pool, its result is applied when it comes back, and it is repeated at most every
// few seconds.
//
// All members belong to the GUI thread.

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <QAbstractTableModel>
#include <QElapsedTimer>
#include <QString>
#include <QTimer>

#include "apps/gui/job_manager.hpp"

namespace alphashape::gui {

class GuiApp;

class JobQueueModel : public QAbstractTableModel {
    Q_OBJECT

public:
    enum Column { TaskColumn, StateColumn, ProgressColumn, RamColumn, ScratchColumn, StatusColumn,
                  ColumnCount };
    /// Roles beyond the display text, for tests and for the pane.
    enum Role {
        JobIdRole = Qt::UserRole + 1,  ///< quint64
        RamGrowthRole,                 ///< quint64: bytes of resident-set growth (peak once done)
        ScratchBytesRole,              ///< quint64
        OutOfCoreRole,                 ///< bool: the task would take its out-of-core path
        BudgetExceededRole,            ///< bool: failed on the memory budget
    };

    explicit JobQueueModel(GuiApp& app, QObject* parent = nullptr);
    ~JobQueueModel() override;

    int rowCount(const QModelIndex& parent = {}) const override;
    int columnCount(const QModelIndex& parent = {}) const override;
    QVariant data(const QModelIndex& index, int role = Qt::DisplayRole) const override;
    QVariant headerData(int section, Qt::Orientation orientation,
                        int role = Qt::DisplayRole) const override;

    /// The job shown in `row`, or nullopt.
    std::optional<JobManager::Job> job_at(int row) const;
    /// The row of a job, or -1.
    int row_of(JobManager::JobId id) const;

    /// Read the resident set once and refresh the running row (the timer calls this about once a
    /// second; tests call it directly). Also starts a scratch measurement when one is due.
    void sample_now();

    /// Interval between samples while a job runs (default 1000 ms).
    void set_sample_interval_ms(int ms);
    /// Smallest time between two scratch measurements (default 3000 ms).
    void set_scratch_refresh_ms(int ms) { scratch_refresh_ms_ = ms; }
    /// Measure scratch on the calling thread instead of the thread pool (tests).
    void set_scratch_async(bool async) { scratch_async_ = async; }

    /// "512 KB", "37 MB", "1.2 GB": a size for a table cell.
    static QString format_size(std::uint64_t bytes);

private:
    struct Row {
        JobManager::Job job;
        std::uint64_t baseline_rss = 0;  ///< resident set when the job started
        std::uint64_t growth = 0;        ///< latest growth over the baseline
        std::uint64_t peak_growth = 0;
        std::uint64_t scratch_bytes = 0;
        bool scratch_truncated = false;
        std::filesystem::path scratch_parent;
        std::set<std::string> scratch_before;  ///< trees that existed before the job
    };

    void on_state_changed(quint64 id, JobManager::State state);
    void on_progress(quint64 id, double percent, const QString& stage);
    void on_finished(quint64 id);
    int ensure_row(quint64 id);
    void refresh_job(int row);
    void start_scratch_measure();
    void apply_scratch(quint64 id, std::uint64_t bytes, bool truncated);
    void update_timer();
    QString ram_text(const Row& row) const;
    QString ram_tooltip(const Row& row) const;

    GuiApp& app_;
    std::vector<Row> rows_;
    QTimer timer_;
    QElapsedTimer scratch_clock_;
    int scratch_refresh_ms_ = 3000;
    bool scratch_async_ = true;
    bool scratch_in_flight_ = false;
    /// Cleared when the model goes away so a measurement that finishes later does nothing.
    std::shared_ptr<bool> alive_;
};

/// The values the task dialog should start on when a job that ran out of memory is retried:
/// every setting the job had, with the task's out-of-core switch turned on where it has one.
/// "BuildDepthMaps" stores on disk (depth_storage = "disk"); the others set out_of_core = "on".
std::vector<std::pair<std::string, ParamValue>> lower_memory_presets(const std::string& task,
                                                                     const Params& params);

}  // namespace alphashape::gui
