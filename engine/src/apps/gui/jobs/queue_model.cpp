#include "apps/gui/jobs/queue_model.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include <QCoreApplication>
#include <QMetaObject>
#include <QStringList>
#include <QThreadPool>

#include "apps/gui/app.hpp"
#include "apps/gui/jobs/scratch_usage.hpp"
#include "base/io/scratch_dir.hpp"
#include "base/platform/memory.hpp"
#include "base/platform/temp.hpp"
#include "common/core/document.hpp"

namespace alphashape::gui {

namespace {
constexpr int kMaxRows = 200;
constexpr int kDefaultSampleMs = 1000;

bool is_final(JobManager::State state) {
    return state == JobManager::State::Succeeded || state == JobManager::State::Failed ||
           state == JobManager::State::Cancelled;
}
}  // namespace

JobQueueModel::JobQueueModel(GuiApp& app, QObject* parent)
    : QAbstractTableModel(parent), app_(app), alive_(std::make_shared<bool>(true)) {
    timer_.setInterval(kDefaultSampleMs);
    connect(&timer_, &QTimer::timeout, this, [this]() { sample_now(); });

    JobManager& jobs = app_.jobs();
    for (const JobManager::Job& job : jobs.jobs()) {
        Row row;
        row.job = job;
        rows_.push_back(std::move(row));
    }
    connect(&jobs, &JobManager::job_state_changed, this,
            [this](quint64 id, JobManager::State state) { on_state_changed(id, state); });
    connect(&jobs, &JobManager::job_progress, this,
            [this](quint64 id, double percent, const QString& stage, qint64) {
                on_progress(id, percent, stage);
            });
    connect(&jobs, &JobManager::job_finished, this,
            [this](quint64 id, JobManager::State, const QString&) { on_finished(id); });
    update_timer();
}

JobQueueModel::~JobQueueModel() {
    *alive_ = false;
}

int JobQueueModel::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : static_cast<int>(rows_.size());
}

int JobQueueModel::columnCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : ColumnCount;
}

QVariant JobQueueModel::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation != Qt::Horizontal || role != Qt::DisplayRole) {
        return {};
    }
    switch (section) {
        case TaskColumn: return tr("Task");
        case StateColumn: return tr("State");
        case ProgressColumn: return tr("Progress");
        case RamColumn: return tr("RAM");
        case ScratchColumn: return tr("Scratch");
        case StatusColumn: return tr("Status");
        default: return {};
    }
}

QString JobQueueModel::format_size(std::uint64_t bytes) {
    constexpr double kKb = 1024.0;
    const double value = static_cast<double>(bytes);
    if (value < kKb) {
        return QStringLiteral("%1 B").arg(bytes);
    }
    if (value < kKb * kKb) {
        return QStringLiteral("%1 KB").arg(std::lround(value / kKb));
    }
    if (value < kKb * kKb * kKb) {
        return QStringLiteral("%1 MB").arg(std::lround(value / (kKb * kKb)));
    }
    return QStringLiteral("%1 GB").arg(value / (kKb * kKb * kKb), 0, 'f', 1);
}

QString JobQueueModel::ram_text(const Row& row) const {
    const JobManager::Job& job = row.job;
    QString text;
    if (job.state == JobManager::State::Running) {
        text = format_size(row.growth);
    } else if (is_final(job.state) && row.peak_growth > 0) {
        text = tr("peak %1").arg(format_size(row.peak_growth));
    }
    if (job.has_estimate && job.estimate.peak_ram_bytes > 0) {
        const QString basis = job.estimate.confident ? tr("measured") : tr("cold model");
        const QString estimate =
            tr("est. %1 (%2)").arg(format_size(job.estimate.peak_ram_bytes), basis);
        text = text.isEmpty() ? estimate : text + QStringLiteral(" / ") + estimate;
    }
    if (job.memory_plan.known && job.memory_plan.out_of_core) {
        const QString note = tr("out-of-core");
        text = text.isEmpty() ? note : text + QStringLiteral(" · ") + note;
    }
    return text;
}

QString JobQueueModel::ram_tooltip(const Row& row) const {
    const JobManager::Job& job = row.job;
    QStringList lines;
    if (job.state == JobManager::State::Running) {
        lines << tr("Resident memory has grown by %1 since the job started.")
                     .arg(format_size(row.growth));
    }
    if (job.has_estimate) {
        lines << tr("Estimated peak %1, from the %2.")
                     .arg(format_size(job.estimate.peak_ram_bytes),
                          job.estimate.confident ? tr("measured runs of this task")
                                                 : tr("cold model"));
    }
    if (job.memory_plan.known) {
        const QString budget = job.memory_plan.budget_bytes == 0
                                   ? tr("no memory limit")
                                   : tr("a memory budget of %1")
                                         .arg(format_size(job.memory_plan.budget_bytes));
        lines << (job.memory_plan.out_of_core
                      ? tr("Under %1 this task works out of core (in-memory working set about "
                           "%2).")
                            .arg(budget, format_size(job.memory_plan.working_set_bytes))
                      : tr("Under %1 this task works in memory (working set about %2).")
                            .arg(budget, format_size(job.memory_plan.working_set_bytes)));
    }
    return lines.join(QLatin1Char('\n'));
}

QVariant JobQueueModel::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() < 0 || index.row() >= static_cast<int>(rows_.size())) {
        return {};
    }
    const Row& row = rows_[static_cast<std::size_t>(index.row())];
    const JobManager::Job& job = row.job;
    switch (role) {
        case JobIdRole: return QVariant::fromValue<quint64>(job.id);
        case RamGrowthRole:
            return QVariant::fromValue<quint64>(
                job.state == JobManager::State::Running ? row.growth : row.peak_growth);
        case ScratchBytesRole: return QVariant::fromValue<quint64>(row.scratch_bytes);
        case OutOfCoreRole: return job.memory_plan.known && job.memory_plan.out_of_core;
        case BudgetExceededRole: return job.budget_exceeded;
        default: break;
    }
    if (role == Qt::ToolTipRole) {
        switch (index.column()) {
            case RamColumn: return ram_tooltip(row);
            case ScratchColumn:
                if (row.scratch_truncated) {
                    return tr("At least this much (the folder is very large).");
                }
                return {};
            case StatusColumn: return job.message;
            default: return {};
        }
    }
    if (role != Qt::DisplayRole) {
        return {};
    }
    switch (index.column()) {
        case TaskColumn: return job.task;
        case StateColumn: return JobManager::state_name(job.state);
        case ProgressColumn:
            return job.state == JobManager::State::Pending
                       ? QString()
                       : QStringLiteral("%1%").arg(std::lround(job.percent));
        case RamColumn: return ram_text(row);
        case ScratchColumn:
            if (row.scratch_bytes == 0) {
                return QStringLiteral("-");
            }
            return format_size(row.scratch_bytes) +
                   (row.scratch_truncated ? QStringLiteral("+") : QString());
        case StatusColumn:
            if (job.state == JobManager::State::Failed) {
                return job.message;
            }
            return job.state == JobManager::State::Running ? job.stage : QString();
        default: return {};
    }
}

std::optional<JobManager::Job> JobQueueModel::job_at(int row) const {
    if (row < 0 || row >= static_cast<int>(rows_.size())) {
        return std::nullopt;
    }
    return rows_[static_cast<std::size_t>(row)].job;
}

int JobQueueModel::row_of(JobManager::JobId id) const {
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        if (rows_[i].job.id == id) {
            return static_cast<int>(i);
        }
    }
    return -1;
}

int JobQueueModel::ensure_row(quint64 id) {
    const int found = row_of(id);
    if (found >= 0) {
        return found;
    }
    const std::optional<JobManager::Job> job = app_.jobs().job(id);
    if (!job) {
        return -1;
    }
    if (static_cast<int>(rows_.size()) >= kMaxRows) {
        beginRemoveRows({}, 0, 0);
        rows_.erase(rows_.begin());
        endRemoveRows();
    }
    const int at = static_cast<int>(rows_.size());
    beginInsertRows({}, at, at);
    Row row;
    row.job = *job;
    rows_.push_back(std::move(row));
    endInsertRows();
    return at;
}

void JobQueueModel::refresh_job(int row) {
    if (row < 0) {
        return;
    }
    Row& target = rows_[static_cast<std::size_t>(row)];
    if (const std::optional<JobManager::Job> job = app_.jobs().job(target.job.id)) {
        target.job = *job;
    }
    Q_EMIT dataChanged(index(row, 0), index(row, ColumnCount - 1));
}

void JobQueueModel::on_state_changed(quint64 id, JobManager::State state) {
    const int row = ensure_row(id);
    if (row < 0) {
        return;
    }
    if (state == JobManager::State::Running) {
        Row& target = rows_[static_cast<std::size_t>(row)];
        target.baseline_rss = platform::current_resident_set_bytes();
        target.growth = 0;
        target.peak_growth = 0;
        // The job's own scratch trees are the ones of this process that appear from now on, under
        // the parent its tasks use: the project's when it has a path, the temp directory if not.
        // Read here, before the worker takes the document: the lock is free at this point.
        const std::string path =
            app_.read_document([](const Document& document) { return document.path(); });
        target.scratch_parent =
            path.empty() ? system_scratch_parent() : project_scratch_parent(path);
        target.scratch_before = list_scratch_names(target.scratch_parent);
        scratch_clock_.invalidate();
    }
    refresh_job(row);
    update_timer();
}

void JobQueueModel::on_progress(quint64 id, double percent, const QString& stage) {
    const int row = row_of(id);
    if (row < 0) {
        return;
    }
    JobManager::Job& job = rows_[static_cast<std::size_t>(row)].job;
    job.percent = percent;
    job.stage = stage;
    Q_EMIT dataChanged(index(row, ProgressColumn), index(row, StatusColumn));
}

void JobQueueModel::on_finished(quint64 id) {
    const int row = ensure_row(id);
    if (row < 0) {
        return;
    }
    Row& target = rows_[static_cast<std::size_t>(row)];
    if (target.baseline_rss != 0) {
        // One last reading, so a short job still shows what it grew by.
        const std::uint64_t rss = platform::current_resident_set_bytes();
        target.growth = rss > target.baseline_rss ? rss - target.baseline_rss : 0;
        target.peak_growth = std::max(target.peak_growth, target.growth);
    }
    refresh_job(row);
    update_timer();
}

void JobQueueModel::update_timer() {
    const bool running = std::any_of(rows_.begin(), rows_.end(), [](const Row& row) {
        return row.job.state == JobManager::State::Running;
    });
    if (running && !timer_.isActive()) {
        timer_.start();
    } else if (!running && timer_.isActive()) {
        timer_.stop();
    }
}

void JobQueueModel::set_sample_interval_ms(int ms) {
    timer_.setInterval(std::max(10, ms));
}

void JobQueueModel::sample_now() {
    const std::uint64_t rss = platform::current_resident_set_bytes();
    for (std::size_t i = 0; i < rows_.size(); ++i) {
        Row& row = rows_[i];
        if (row.job.state != JobManager::State::Running) {
            continue;
        }
        row.growth = rss > row.baseline_rss ? rss - row.baseline_rss : 0;
        row.peak_growth = std::max(row.peak_growth, row.growth);
        const int at = static_cast<int>(i);
        Q_EMIT dataChanged(index(at, RamColumn), index(at, RamColumn));
    }
    start_scratch_measure();
}

void JobQueueModel::start_scratch_measure() {
    if (scratch_in_flight_) {
        return;
    }
    if (scratch_clock_.isValid() && scratch_clock_.elapsed() < scratch_refresh_ms_) {
        return;
    }
    const auto running = std::find_if(rows_.begin(), rows_.end(), [](const Row& row) {
        return row.job.state == JobManager::State::Running;
    });
    if (running == rows_.end() || running->scratch_parent.empty()) {
        return;
    }
    scratch_clock_.restart();
    const quint64 id = running->job.id;
    const std::filesystem::path parent = running->scratch_parent;
    const std::set<std::string> before = running->scratch_before;
    const long long pid = static_cast<long long>(platform::process_id());
    if (!scratch_async_) {
        const ScratchUsage usage = measure_scratch(parent, before, pid);
        apply_scratch(id, usage.bytes, usage.truncated);
        return;
    }
    scratch_in_flight_ = true;
    const std::weak_ptr<bool> alive = alive_;
    QThreadPool::globalInstance()->start([this, alive, id, parent, before, pid]() {
        const ScratchUsage usage = measure_scratch(parent, before, pid);
        QMetaObject::invokeMethod(
            QCoreApplication::instance(),
            [this, alive, id, usage]() {
                const std::shared_ptr<bool> still = alive.lock();
                if (!still || !*still) {
                    return;
                }
                scratch_in_flight_ = false;
                apply_scratch(id, usage.bytes, usage.truncated);
            },
            Qt::QueuedConnection);
    });
}

void JobQueueModel::apply_scratch(quint64 id, std::uint64_t bytes, bool truncated) {
    const int row = row_of(id);
    if (row < 0) {
        return;
    }
    Row& target = rows_[static_cast<std::size_t>(row)];
    target.scratch_bytes = bytes;
    target.scratch_truncated = truncated;
    Q_EMIT dataChanged(index(row, ScratchColumn), index(row, ScratchColumn));
}

std::vector<std::pair<std::string, ParamValue>> lower_memory_presets(const std::string& task,
                                                                     const Params& params) {
    std::vector<std::pair<std::string, ParamValue>> presets;
    for (const std::string& name : params.explicitly_set()) {
        presets.emplace_back(name, params.get(name));
    }
    const std::string switch_name = task == "BuildDepthMaps" ? "depth_storage" : "out_of_core";
    const std::string switch_value = task == "BuildDepthMaps" ? "disk" : "on";
    if (params.declares(switch_name)) {
        const auto existing = std::find_if(presets.begin(), presets.end(),
                                           [&](const auto& entry) { return entry.first == switch_name; });
        if (existing != presets.end()) {
            existing->second = ParamValue{switch_value};
        } else {
            presets.emplace_back(switch_name, ParamValue{switch_value});
        }
    }
    return presets;
}

}  // namespace alphashape::gui
