#pragma once

// JobManager: runs engine tasks on a worker thread so the window stays responsive.
//
// One job runs at a time; further submissions wait in FIFO order. A job moves
// Pending -> Running -> Succeeded | Failed | Cancelled. The worker holds the document's
// exclusive DocumentLock for the whole task (see GuiApp::document_lock()); the GUI disables the
// actions that would touch the document for as long as busy() is true.
//
// All public functions and all signals belong to the GUI thread. The worker posts its progress
// and its result back as queued calls, so nothing GUI-side runs on the worker.
//
// Cancellation is cooperative: cancel() raises the flag behind Progress::cancelled, which the
// tasks poll at their stage / work-item boundaries and answer by throwing. A job that was asked
// to cancel and then threw CancelledError (or was still pending) ends Cancelled; one that
// finished anyway ends Succeeded; any other exception ends Failed, cancel requested or not.
//
// Tasks mutate the document in place, so a job that ends Failed or Cancelled after its task
// started may have left partial changes: the undo history is cleared and the document marked
// dirty, exactly as for Succeeded. Only a job that failed before it reached a task's apply()
// (unknown task, unknown chunk) leaves the document alone.

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <QElapsedTimer>
#include <QObject>
#include <QString>

#include "apps/gui/jobs/estimate.hpp"
#include "common/tasks/params.hpp"
#include "common/tasks/registry.hpp"

namespace alphashape::gui {

class GuiApp;

class JobManager : public QObject {
    Q_OBJECT

public:
    using JobId = quint64;

    /// Unknown is never a job's own state; state() returns it for an id it does not know.
    enum class State { Pending, Running, Succeeded, Failed, Cancelled, Unknown };
    Q_ENUM(State)

    /// What the manager remembers about a job (also after it finished).
    struct Job {
        JobId id = 0;
        QString task;
        State state = State::Pending;
        double percent = 0.0;  ///< overall, 0..100, never decreases
        QString stage;         ///< current stage name, "" before the first report
        QString message;       ///< failure reason (Failed) or short note
        qint64 elapsed_ms = 0; ///< set when the job finished
        /// What the job was asked to do, kept so a failed job can be retried with other settings.
        Params params;
        std::int32_t chunk_id = -1;
        /// Project path and chunk a cancelled job ran on, captured when it finished,
        /// so can_resume can look for its checkpoint folder without the document lock.
        std::string project_path;
        std::int32_t target_chunk_id = -1;
        /// The estimate made when the job started (see has_estimate).
        bool has_estimate = false;
        Estimate estimate;
        /// Whether the task would take its out-of-core path under the budget at start.
        MemoryPlan memory_plan;
        /// The job failed because a memory request did not fit the budget. The two figures are
        /// what the engine reported (0 when it did not say); `message` already reads
        /// "memory budget exceeded: need X GB, budget Y GB".
        bool budget_exceeded = false;
        std::uint64_t budget_need_bytes = 0;
        std::uint64_t budget_limit_bytes = 0;
    };

    explicit JobManager(GuiApp& app);
    ~JobManager() override;

    /// Queue `task_name` with `params`. `chunk_id` >= 0 makes that chunk the active one for the
    /// run; -1 keeps the active chunk. Returns at once. Problems with the task itself (unknown
    /// name, bad parameter values) are reported by the job ending Failed, not by throwing.
    /// Throws alphashape::Error only when the manager is shutting down.
    JobId submit(const std::string& task_name, Params params, std::int32_t chunk_id = -1);

    /// True when job `id` ended Cancelled, its task declares a Bool `resume` parameter, and a
    /// checkpoint folder for that task, chunk and settings exists (a cancelled in-memory run
    /// that left no folder starts over, so it is not offered). A job that Failed keeps Retry.
    bool can_resume(JobId id) const;
    /// Queue the cancelled job `id` again with `resume` on and every other setting as it was
    /// (same chunk). Returns the new job's id, or 0 when `can_resume(id)` is false. Throws
    /// alphashape::Error only when the manager is shutting down.
    JobId resume(JobId id);

    /// Ask the running job to stop. No-op when nothing runs. Queued jobs stay queued.
    void cancel();
    /// Cancel one job: a pending job is dropped at once, the running one is asked to stop.
    /// False when the id is unknown or already finished.
    bool cancel(JobId id);
    /// Cancel the running job and drop every pending one.
    void cancel_all();

    /// Cancel everything and block until the worker thread has ended (the window uses this when
    /// the user quits while a job runs). The manager stays usable.
    void cancel_all_and_wait();
    /// Same, and refuse further submissions. Called when the application goes away.
    void shutdown();

    /// True while a job is pending or running: the document must not be touched meanwhile.
    bool busy() const { return !queue_.empty(); }
    std::optional<JobId> running_job() const;
    std::size_t pending_count() const;
    std::optional<Job> job(JobId id) const;
    /// Every job the manager remembers, oldest first: the finished ones, then the running and
    /// pending ones.
    std::vector<Job> jobs() const;
    /// State of a job; an id the manager never issued (or has forgotten) reports Unknown.
    State state(JobId id) const;

    /// Replace the registry tasks are looked up in (default: the built-in one). Tests register
    /// their own tasks this way. Not allowed while busy.
    void set_registry(const TaskRegistry* registry);

    /// Measured throughput of the current project, reloaded when the document's
    /// path changes. An unsaved project keeps its rows in memory only.
    const ThroughputHistory& throughput_history();

    static QString state_name(State state);

Q_SIGNALS:
    void job_state_changed(quint64 id, JobManager::State state);
    /// Overall percent (0..100, monotonic per job), the stage name, and an ETA in milliseconds
    /// (-1 until it can be estimated).
    void job_progress(quint64 id, double percent, const QString& stage, qint64 eta_ms);
    /// A job reached a final state. `message` is the failure reason for Failed.
    void job_finished(quint64 id, JobManager::State state, const QString& message);
    /// Emitted when busy() flips.
    void busy_changed(bool busy);

private:
    struct Request {
        Job job;
        std::string task_name;
        Params params;
        std::int32_t chunk_id = -1;
        /// Process-wide peak-RSS mark sampled when the job started; the run
        /// only gets credit for the peak when it ends above this.
        std::uint64_t peak_rss_before = 0;
    };

    /// State shared with the worker thread.
    struct Worker {
        std::atomic<bool> cancel{false};
        std::mutex mutex;  // guards the fields below
        std::string stage;
        double fraction = 0.0;
        bool progress_posted = false;
        bool done = false;
        std::string error;  // empty on success
        bool cancelled_error = false;  // the error was a CancelledError
        bool touched_document = false; // a task may have started changing the document
        bool budget_error = false;     // the failure was a BudgetError
        std::uint64_t budget_need = 0;
        std::uint64_t budget_limit = 0;
        std::thread thread;
    };

    GuiApp& app_;
    const TaskRegistry* registry_;
    std::deque<Request> queue_;  ///< front = the running job (once started)
    std::vector<Job> history_;   ///< finished jobs, oldest first, bounded
    std::shared_ptr<Worker> worker_;
    std::vector<std::string> stages_;  ///< stage names of the running task
    QElapsedTimer clock_;
    JobId next_id_ = 1;
    bool shutting_down_ = false;
    ThroughputHistory throughput_;
    std::string history_project_;
    /// Identity of the document the rows belong to. A counter (not the raw
    /// pointer, which an allocator may reuse) is bumped on document_replaced so
    /// a new document always starts empty even when its path is still "".
    std::uint64_t document_generation_ = 0;
    std::uint64_t history_generation_ = 0;

    void sync_history();
    void start_next();
    /// Fill `request.job`'s estimate and memory plan from the document as it is now.
    void estimate_request(Request& request);
    void run_worker(const std::shared_ptr<Worker>& worker, Request request,
                    std::shared_ptr<Document> document);
    void deliver_progress(const std::shared_ptr<Worker>& worker);
    void worker_done(const std::shared_ptr<Worker>& worker);
    void finish_current(State final_state, const QString& message, bool touched_document);
    void set_state(Request& request, State next);
};

}  // namespace alphashape::gui
