#include "apps/gui/job_manager.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#include <QMetaObject>

#include "apps/gui/app.hpp"
#include "base/platform/memory.hpp"
#include "base/utils/error.hpp"
#include "apps/gui/jobs/memory_settings.hpp"
#include "base/utils/log.hpp"
#include "common/core/document.hpp"
#include "common/core/memory_budget.hpp"
#include "common/tasks/checkpoint.hpp"

namespace alphashape::gui {

namespace {
constexpr std::size_t kMaxHistory = 200;
/// Progress is never reported as exactly "done" before the task returns.
constexpr double kMinEtaPercent = 2.0;
}  // namespace

JobManager::JobManager(GuiApp& app) : QObject(nullptr), app_(app), registry_(&builtin_registry()) {
    QObject::connect(&app_, &GuiApp::document_replaced, this,
                     [this]() { ++document_generation_; });
    sync_history();
}

void JobManager::sync_history() {
    // Both the path and the document identity matter: replacing an unsaved
    // project (File/New) leaves the path empty, so the path alone would let the
    // previous document's rows leak into the new one. Read under the shared
    // lock: the path belongs to the document, not to this manager.
    const std::string path = app_.read_document(
        [](const Document& document) { return document.path(); });
    const bool same_document = document_generation_ == history_generation_;
    if (same_document && path == history_project_) {
        return;
    }
    const std::string previous_path = history_project_;
    history_generation_ = document_generation_;
    history_project_ = path;
    ThroughputHistory carried;
    if (same_document && previous_path.empty() && !path.empty()) {
        // A project that was unsaved when its rows were measured now has a
        // home: keep them rather than starting over at the new path.
        carried = throughput_;
    }
    if (path.empty()) {
        throughput_.clear();
        return;
    }
    FileThroughputStore store(history_path_for_project(path));
    throughput_ = store.load();
    for (const ThroughputRow& row : carried.all()) {
        throughput_.add(row);
        store.append(row);
    }
}

const ThroughputHistory& JobManager::throughput_history() {
    sync_history();
    return throughput_;
}

JobManager::~JobManager() {
    shutdown();
}

QString JobManager::state_name(State state) {
    switch (state) {
        case State::Pending: return QStringLiteral("pending");
        case State::Running: return QStringLiteral("running");
        case State::Succeeded: return QStringLiteral("succeeded");
        case State::Failed: return QStringLiteral("failed");
        case State::Cancelled: return QStringLiteral("cancelled");
        case State::Unknown: return QStringLiteral("unknown");
    }
    return QStringLiteral("?");
}

void JobManager::set_registry(const TaskRegistry* registry) {
    if (registry == nullptr) {
        throw ValueError("the job manager needs a task registry");
    }
    if (busy()) {
        throw Error("cannot change the task registry while a job is active");
    }
    registry_ = registry;
}

// --- Queries -------------------------------------------------------------------------------

std::optional<JobManager::JobId> JobManager::running_job() const {
    if (!queue_.empty() && queue_.front().job.state == State::Running) {
        return queue_.front().job.id;
    }
    return std::nullopt;
}

std::size_t JobManager::pending_count() const {
    return queue_.empty() ? 0 : queue_.size() - (running_job() ? 1 : 0);
}

std::vector<JobManager::Job> JobManager::jobs() const {
    std::vector<Job> all = history_;
    for (const Request& request : queue_) {
        all.push_back(request.job);
    }
    return all;
}

std::optional<JobManager::Job> JobManager::job(JobId id) const {
    for (const Request& request : queue_) {
        if (request.job.id == id) {
            return request.job;
        }
    }
    for (const Job& finished : history_) {
        if (finished.id == id) {
            return finished;
        }
    }
    return std::nullopt;
}

JobManager::State JobManager::state(JobId id) const {
    const std::optional<Job> found = job(id);
    return found ? found->state : State::Unknown;
}

// --- Submitting and cancelling ---------------------------------------------------------------

bool JobManager::can_resume(JobId id) const {
    const std::optional<Job> found = job(id);
    if (!found || found->state != State::Cancelled || !found->params.declares("resume")) {
        return false;
    }
    const std::int32_t chunk_id =
        found->target_chunk_id >= 0 ? found->target_chunk_id : found->chunk_id;
    if (chunk_id < 0) {
        return false;
    }
    return has_resume_scratch(found->project_path, found->task.toStdString(),
                              params_fingerprint(found->params), chunk_id);
}

JobManager::JobId JobManager::resume(JobId id) {
    if (!can_resume(id)) {
        return 0;
    }
    const std::optional<Job> found = job(id);
    Params params = found->params;
    params.set("resume", ParamValue{true});
    const std::int32_t chunk_id =
        found->chunk_id >= 0 ? found->chunk_id : found->target_chunk_id;
    return submit(found->task.toStdString(), std::move(params), chunk_id);
}

JobManager::JobId JobManager::submit(const std::string& task_name, Params params,
                                     std::int32_t chunk_id) {
    if (shutting_down_) {
        throw Error("the job manager is shutting down");
    }
    Request request;
    request.job.id = next_id_++;
    request.job.task = QString::fromStdString(task_name);
    request.task_name = task_name;
    request.params = std::move(params);
    request.chunk_id = chunk_id;
    request.job.params = request.params;
    request.job.chunk_id = chunk_id;
    const JobId id = request.job.id;

    const bool was_idle = queue_.empty();
    queue_.push_back(std::move(request));
    if (was_idle) {
        Q_EMIT busy_changed(true);
    }
    Q_EMIT job_state_changed(id, State::Pending);
    if (was_idle) {
        start_next();
    }
    return id;
}

void JobManager::cancel() {
    if (worker_ && running_job()) {
        worker_->cancel.store(true);
        Q_EMIT app_.log_message(LogLevel::Info,
                                tr("Cancelling %1...").arg(queue_.front().job.task));
    }
}

bool JobManager::cancel(JobId id) {
    if (running_job() && queue_.front().job.id == id) {
        cancel();
        return true;
    }
    for (auto it = queue_.begin(); it != queue_.end(); ++it) {
        if (it->job.id != id) {
            continue;
        }
        Job dropped = it->job;
        queue_.erase(it);
        dropped.state = State::Cancelled;
        history_.push_back(dropped);
        if (history_.size() > kMaxHistory) {
            history_.erase(history_.begin());
        }
        Q_EMIT job_state_changed(id, State::Cancelled);
        Q_EMIT job_finished(id, State::Cancelled, QString());
        return true;
    }
    return false;
}

void JobManager::cancel_all() {
    std::vector<JobId> pending;
    for (std::size_t i = running_job() ? 1 : 0; i < queue_.size(); ++i) {
        pending.push_back(queue_[i].job.id);
    }
    for (const JobId id : pending) {
        cancel(id);
    }
    cancel();
}

void JobManager::shutdown() {
    shutting_down_ = true;
    cancel_all_and_wait();
}

void JobManager::cancel_all_and_wait() {
    cancel_all();
    if (worker_) {
        worker_->cancel.store(true);
        const std::shared_ptr<Worker> worker = worker_;
        if (worker->thread.joinable()) {
            worker->thread.join();
        }
        worker_done(worker);
    }
}

// --- Running ---------------------------------------------------------------------------------

void JobManager::set_state(Request& request, State next) {
    request.job.state = next;
    Q_EMIT job_state_changed(request.job.id, next);
}

void JobManager::estimate_request(Request& request) {
    try {
        ChunkFacts facts;
        const bool have_chunk = app_.read_document([&](const Document& document) {
            const std::int32_t wanted =
                request.chunk_id >= 0 ? request.chunk_id : document.active_chunk_id();
            for (const std::shared_ptr<Chunk>& candidate : document.workspace().chunks()) {
                if (candidate != nullptr && candidate->id() == wanted) {
                    facts = chunk_facts(*candidate);
                    return true;
                }
            }
            return false;
        });
        if (!have_chunk) {
            return;
        }
        // Read after the document lambda ends: the history lookup takes the same lock.
        request.job.estimate = estimate_task(*registry_, request.task_name, request.params, facts,
                                             throughput_history());
        request.job.has_estimate = true;
        request.job.memory_plan = plan_memory(request.task_name, request.params, facts,
                                              core::MemoryBudget::global().limit());
    } catch (...) {
        // An estimate is a courtesy: never let it stop the job.
    }
}

void JobManager::start_next() {
    if (queue_.empty() || worker_) {
        return;
    }
    Request& front = queue_.front();
    // The memory and scratch preferences apply to the job about to start.
    apply_memory_settings(app_.preferences().memory_limit_mb,
                          app_.preferences().scratch_soft_limit_mb);
    estimate_request(front);
    // The peak-RSS counter is process-wide, so remember its value at the start:
    // the run may only claim the peak when it ends above this mark.
    front.peak_rss_before = platform::peak_resident_set_bytes();
    stages_.clear();
    if (const TaskEntry* entry = registry_->find(front.task_name)) {
        for (const Stage& stage : entry->task->stages()) {
            stages_.push_back(stage.name);
        }
    }
    clock_.start();
    worker_ = std::make_shared<Worker>();
    set_state(front, State::Running);
    Q_EMIT app_.log_message(LogLevel::Info, tr("Started %1").arg(front.job.task));

    // The worker gets its own copy of the request, and keeps the document alive.
    std::shared_ptr<Worker> worker = worker_;
    worker->thread = std::thread([this, worker, request = front, document = app_.shared_document()]() mutable {
        run_worker(worker, std::move(request), std::move(document));
    });
}

void JobManager::run_worker(const std::shared_ptr<Worker>& worker, Request request,
                            std::shared_ptr<Document> document) {
    std::string error;
    bool cancelled_error = false;
    bool touched = false;
    bool budget_error = false;
    std::uint64_t budget_need = 0;
    std::uint64_t budget_limit = 0;
    try {
        std::unique_lock<std::shared_mutex> lock = app_.document_lock().write();
        const std::int32_t previous_active = document->active_chunk_id();
        if (request.chunk_id >= 0) {
            if (document->workspace().find_chunk(request.chunk_id) == nullptr) {
                throw Error("there is no chunk with id " + std::to_string(request.chunk_id));
            }
            document->set_active_chunk_id(request.chunk_id);
        }

        Progress progress;
        progress.report = [this, &worker](const std::string& stage, double fraction) {
            bool post = false;
            {
                std::lock_guard<std::mutex> guard(worker->mutex);
                worker->stage = stage;
                worker->fraction = fraction;
                post = !worker->progress_posted;
                worker->progress_posted = true;
            }
            if (post) {
                QMetaObject::invokeMethod(
                    this, [this, worker]() { deliver_progress(worker); }, Qt::QueuedConnection);
            }
        };
        progress.cancelled = [&worker]() { return worker->cancel.load(); };

        try {
            touched = true;  // from here on a task may have changed the document
            run_task(*registry_, *document, request.task_name, request.params, progress);
        } catch (...) {
            // A task that did not finish must leave the document as it found it.
            document->set_active_chunk_id(previous_active);
            throw;
        }
    } catch (const UnsupportedTaskError& e) {
        touched = false;  // rejected by the registry lookup, before any task code ran
        error = e.what();
    } catch (const CancelledError& e) {
        cancelled_error = true;
        error = e.what();
        if (error.empty()) {
            error = "the task was cancelled";
        }
    } catch (const BudgetError& e) {
        budget_error = true;
        budget_need = e.need_bytes();
        budget_limit = e.budget_bytes();
        error = e.what();
        if (error.empty()) {
            error = "the memory budget was exceeded";
        }
    } catch (const std::exception& e) {
        error = e.what();
        if (error.empty()) {
            error = "the task failed";
        }
    } catch (...) {
        error = "the task failed with an unknown error";
    }
    {
        std::lock_guard<std::mutex> guard(worker->mutex);
        worker->error = std::move(error);
        worker->cancelled_error = cancelled_error;
        worker->touched_document = touched;
        worker->budget_error = budget_error;
        worker->budget_need = budget_need;
        worker->budget_limit = budget_limit;
        worker->done = true;
    }
    QMetaObject::invokeMethod(
        this, [this, worker]() { worker_done(worker); }, Qt::QueuedConnection);
}

void JobManager::deliver_progress(const std::shared_ptr<Worker>& worker) {
    std::string stage;
    double fraction = 0.0;
    {
        std::lock_guard<std::mutex> guard(worker->mutex);
        stage = worker->stage;
        fraction = worker->fraction;
        worker->progress_posted = false;
    }
    if (worker != worker_ || queue_.empty()) {
        return;  // a late update for a job that already ended
    }
    Job& current = queue_.front().job;
    fraction = std::clamp(fraction, 0.0, 1.0);

    double percent = current.percent;
    const auto at = std::find(stages_.begin(), stages_.end(), stage);
    if (at != stages_.end()) {
        percent = 100.0 * (static_cast<double>(at - stages_.begin()) + fraction) /
                  static_cast<double>(stages_.size());
    } else if (stages_.empty()) {
        percent = 100.0 * fraction;
    }
    // Overall progress never goes backwards, whatever order a task reports in.
    current.percent = std::clamp(std::max(current.percent, percent), 0.0, 100.0);

    const QString stage_name = QString::fromStdString(stage);
    if (stage_name != current.stage) {
        current.stage = stage_name;
        Q_EMIT app_.log_message(LogLevel::Info,
                                tr("%1: stage %2").arg(current.task, stage_name));
    }
    qint64 eta = -1;
    if (current.percent >= kMinEtaPercent && current.percent < 100.0) {
        eta = static_cast<qint64>(static_cast<double>(clock_.elapsed()) *
                                  (100.0 - current.percent) / current.percent);
    }
    Q_EMIT job_progress(current.id, current.percent, current.stage, eta);
}

void JobManager::worker_done(const std::shared_ptr<Worker>& worker) {
    if (worker != worker_) {
        return;  // already finalised by shutdown()
    }
    if (worker->thread.joinable()) {
        worker->thread.join();
    }
    std::string error;
    bool cancelled_error = false;
    bool touched = false;
    bool budget_error = false;
    std::uint64_t budget_need = 0;
    std::uint64_t budget_limit = 0;
    {
        std::lock_guard<std::mutex> guard(worker->mutex);
        error = worker->error;
        cancelled_error = worker->cancelled_error;
        touched = worker->touched_document;
        budget_error = worker->budget_error;
        budget_need = worker->budget_need;
        budget_limit = worker->budget_limit;
    }
    worker_.reset();
    if (error.empty()) {
        finish_current(State::Succeeded, QString(), true);
    } else if (cancelled_error) {
        finish_current(State::Cancelled, QString(), touched);
    } else if (budget_error) {
        // The structured figures, not the message text, make the status line.
        queue_.front().job.budget_exceeded = true;
        queue_.front().job.budget_need_bytes = budget_need;
        queue_.front().job.budget_limit_bytes = budget_limit;
        finish_current(State::Failed,
                       QString::fromStdString(
                           budget_exceeded_message(budget_need, budget_limit, error)),
                       touched);
    } else {
        finish_current(State::Failed, QString::fromStdString(error), touched);
    }
}

void JobManager::finish_current(State final_state, const QString& message,
                                bool touched_document) {
    Request request = std::move(queue_.front());
    queue_.pop_front();
    Job done = std::move(request.job);
    done.state = final_state;
    done.message = message;
    done.elapsed_ms = clock_.elapsed();
    if (final_state == State::Cancelled) {
        app_.read_document([&done](const Document& document) {
            done.project_path = document.path();
            done.target_chunk_id =
                done.chunk_id >= 0 ? done.chunk_id : document.active_chunk_id();
        });
    }

    if (final_state == State::Succeeded) {
        sync_history();
        const std::uint64_t peak_rss = recorded_peak_rss(
            request.peak_rss_before, platform::peak_resident_set_bytes());
        const double seconds =
            static_cast<double>(done.elapsed_ms) / 1000.0;
        app_.read_document([this, &request, seconds, peak_rss](const Document& document) {
            const std::int32_t active = document.active_chunk_id();
            const Chunk* chunk = nullptr;
            for (const std::shared_ptr<Chunk>& candidate : document.workspace().chunks()) {
                if (candidate != nullptr && candidate->id() == active) {
                    chunk = candidate.get();
                    break;
                }
            }
            if (chunk == nullptr) {
                return;
            }
            const ThroughputRow row = throughput_row_for(request.task_name, request.params,
                                                         *chunk, seconds, peak_rss);
            throughput_.add(row);
            if (!document.path().empty()) {
                FileThroughputStore(history_path_for_project(document.path())).append(row);
            }
        });
    }

    if (touched_document) {
        // The task changed (or, if it stopped early, may have partly changed) the document in
        // ways the undo stack cannot reverse.
        app_.task_changed_document();
    }
    if (final_state == State::Succeeded) {
        done.percent = 100.0;
        Q_EMIT job_progress(done.id, 100.0, done.stage, 0);
    }
    history_.push_back(done);
    if (history_.size() > kMaxHistory) {
        history_.erase(history_.begin());
    }

    switch (final_state) {
        case State::Succeeded:
            Q_EMIT app_.log_message(LogLevel::Info, tr("%1 finished").arg(done.task));
            break;
        case State::Failed:
            Q_EMIT app_.log_message(LogLevel::Error,
                                    tr("%1 failed: %2").arg(done.task, message));
            break;
        default:
            Q_EMIT app_.log_message(LogLevel::Warn, tr("%1 cancelled").arg(done.task));
            break;
    }
    Q_EMIT job_state_changed(done.id, final_state);
    Q_EMIT job_finished(done.id, final_state, message);

    if (queue_.empty()) {
        Q_EMIT busy_changed(false);
    } else if (!shutting_down_) {
        start_next();
    }
}

}  // namespace alphashape::gui
