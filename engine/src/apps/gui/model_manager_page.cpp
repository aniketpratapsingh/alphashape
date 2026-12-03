#include "apps/gui/model_manager_page.hpp"

#include <algorithm>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <QHBoxLayout>
#include <QHeaderView>
#include <QLabel>
#include <QLocale>
#include <QMessageBox>
#include <QMetaObject>
#include <QProgressBar>
#include <QPushButton>
#include <QTableWidget>
#include <QTableWidgetItem>
#include <QVBoxLayout>

#include "base/platform/env.hpp"
#include "base/utils/error.hpp"

namespace alphashape::gui {

namespace {

enum Column { TaskColumn = 0, ModelColumn, StatusColumn, SizeColumn, LicenceColumn, ColumnCount };

bool file_exists(const std::string& path) {
    std::error_code ec;
    return std::filesystem::exists(platform::path_from_utf8(path), ec);
}

}  // namespace

ModelManagerPage::ModelManagerPage(std::shared_ptr<ml::ModelManager> manager, QWidget* parent)
    : QWidget(parent), manager_(std::move(manager)) {
    setObjectName(QStringLiteral("models.page"));

    licence_handler_ = [this](const ml::ModelEntry& entry) {
        const QString text =
            tr("%1 is distributed under the %2 licence.\n\nSource: %3\n\nDownload it?")
                .arg(QString::fromStdString(entry.name), QString::fromStdString(entry.licence),
                     QString::fromStdString(entry.source_page));
        return QMessageBox::question(this, tr("Download model"), text) == QMessageBox::Yes;
    };
    remove_handler_ = [this](const ml::ModelEntry& entry) {
        return QMessageBox::question(this, tr("Remove model"),
                                     tr("Delete the downloaded file of %1?")
                                         .arg(QString::fromStdString(entry.name))) ==
               QMessageBox::Yes;
    };

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);

    auto* intro = new QLabel(
        tr("Machine-learning models are not shipped with the application. Each one is "
           "downloaded on first use; its licence is shown before the first download. Stored in "
           "%1")
            .arg(QString::fromStdString(manager_->model_dir())),
        this);
    intro->setObjectName(QStringLiteral("models.intro"));
    intro->setWordWrap(true);
    layout->addWidget(intro);

    table_ = new QTableWidget(this);
    table_->setObjectName(QStringLiteral("models.table"));
    table_->setColumnCount(ColumnCount);
    table_->setHorizontalHeaderLabels(
        {tr("Task"), tr("Model"), tr("Status"), tr("Size"), tr("Licence")});
    table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    table_->setSelectionMode(QAbstractItemView::SingleSelection);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->verticalHeader()->setVisible(false);
    table_->horizontalHeader()->setStretchLastSection(true);
    layout->addWidget(table_, 1);

    auto* row = new QHBoxLayout();
    download_ = new QPushButton(tr("Download"), this);
    download_->setObjectName(QStringLiteral("models.download"));
    remove_ = new QPushButton(tr("Remove"), this);
    remove_->setObjectName(QStringLiteral("models.remove"));
    verify_ = new QPushButton(tr("Verify"), this);
    verify_->setObjectName(QStringLiteral("models.verify"));
    row->addWidget(download_);
    row->addWidget(remove_);
    row->addWidget(verify_);
    row->addStretch(1);
    layout->addLayout(row);

    progress_ = new QProgressBar(this);
    progress_->setObjectName(QStringLiteral("models.progress"));
    progress_->setRange(0, 100);
    progress_->setVisible(false);
    layout->addWidget(progress_);

    message_ = new QLabel(this);
    message_->setObjectName(QStringLiteral("models.message"));
    message_->setWordWrap(true);
    layout->addWidget(message_);

    populate();

    connect(table_, &QTableWidget::itemSelectionChanged, this, [this]() { update_buttons(); });
    connect(download_, &QPushButton::clicked, this, [this]() { download_selected(); });
    connect(remove_, &QPushButton::clicked, this, [this]() { remove_selected(); });
    connect(verify_, &QPushButton::clicked, this, [this]() { verify_selected(); });
    update_buttons();
}

ModelManagerPage::~ModelManagerPage() {
    // A running transfer is told to stop (it keeps its partial file, so the next Download
    // resumes) and joined: the worker holds the manager and posts to this page.
    cancel_ = true;
    if (worker_.joinable()) {
        worker_.join();
    }
}

QWidget* ModelManagerPage::create_default(QWidget* parent) {
    try {
        return new ModelManagerPage(std::make_shared<ml::ModelManager>(), parent);
    } catch (const std::exception& error) {
        auto* label = new QLabel(
            tr("The model store is not available: %1").arg(QString::fromUtf8(error.what())),
            parent);
        label->setObjectName(QStringLiteral("models.unavailable"));
        label->setWordWrap(true);
        return label;
    }
}

void ModelManagerPage::populate() {
    std::vector<ml::ModelEntry> entries = manager_->index();
    // Grouped by task, then by name.
    std::stable_sort(entries.begin(), entries.end(),
                     [](const ml::ModelEntry& a, const ml::ModelEntry& b) {
                         return a.task != b.task ? a.task < b.task : a.name < b.name;
                     });
    table_->setRowCount(static_cast<int>(entries.size()));
    for (int i = 0; i < static_cast<int>(entries.size()); ++i) {
        const ml::ModelEntry& entry = entries[static_cast<std::size_t>(i)];
        table_->setItem(i, TaskColumn, new QTableWidgetItem(QString::fromStdString(entry.task)));
        table_->setItem(i, ModelColumn, new QTableWidgetItem(QString::fromStdString(entry.name)));
        table_->setItem(i, StatusColumn, new QTableWidgetItem());
        table_->setItem(i, SizeColumn,
                        new QTableWidgetItem(QLocale().formattedDataSize(
                            static_cast<qint64>(entry.bytes))));
        table_->setItem(i, LicenceColumn,
                        new QTableWidgetItem(QString::fromStdString(entry.licence)));
        // Opening Preferences must not hash a file of hundreds of megabytes per model: a file
        // that is there is "Installed" until Verify (or a download) checks it.
        set_state(i, file_exists(manager_->model_path(entry.name)) ? State::Installed
                                                                   : State::NotDownloaded);
    }
    table_->resizeColumnsToContents();
}

void ModelManagerPage::set_state(int row, State state) {
    QString text;
    switch (state) {
        case State::NotDownloaded: text = tr("Not downloaded"); break;
        case State::Installed: text = tr("Installed"); break;
        case State::Downloading: text = tr("Downloading"); break;
        case State::Ready: text = tr("Ready"); break;
        case State::Corrupt: text = tr("Corrupt"); break;
        case State::Failed: text = tr("Failed"); break;
    }
    if (QTableWidgetItem* item = table_->item(row, StatusColumn)) {
        item->setText(text);
        item->setData(Qt::UserRole, static_cast<int>(state));
    }
}

int ModelManagerPage::row_count() const { return table_->rowCount(); }

QString ModelManagerPage::model_name(int row) const {
    const QTableWidgetItem* item = table_->item(row, ModelColumn);
    return item != nullptr ? item->text() : QString();
}

int ModelManagerPage::row_of(const QString& name) const {
    for (int i = 0; i < table_->rowCount(); ++i) {
        if (model_name(i) == name) {
            return i;
        }
    }
    return -1;
}

QString ModelManagerPage::status_text(int row) const {
    const QTableWidgetItem* item = table_->item(row, StatusColumn);
    return item != nullptr ? item->text() : QString();
}

QString ModelManagerPage::message() const { return message_->text(); }

void ModelManagerPage::select_row(int row) {
    if (row >= 0 && row < table_->rowCount()) {
        table_->selectRow(row);
    }
    update_buttons();
}

void ModelManagerPage::set_licence_handler(LicenceHandler handler) {
    licence_handler_ = std::move(handler);
}

void ModelManagerPage::set_remove_handler(ConfirmHandler handler) {
    remove_handler_ = std::move(handler);
}

const ml::ModelEntry* ModelManagerPage::selected_entry() const {
    const QList<QTableWidgetSelectionRange> ranges = table_->selectedRanges();
    if (ranges.isEmpty()) {
        return nullptr;
    }
    const QString name = model_name(ranges.front().topRow());
    for (const ml::ModelEntry& entry : manager_->index()) {
        if (QString::fromStdString(entry.name) == name) {
            return &entry;
        }
    }
    return nullptr;
}

void ModelManagerPage::update_buttons() {
    const ml::ModelEntry* entry = selected_entry();
    const bool usable = entry != nullptr && !busy_;
    download_->setEnabled(usable && entry->pinned());
    download_->setToolTip(entry != nullptr && !entry->pinned()
                              ? tr("This model's digest is not pinned yet, so it cannot be "
                                   "downloaded. Place the file in the store by hand.")
                              : QString());
    remove_->setEnabled(usable);
    verify_->setEnabled(usable);
}

void ModelManagerPage::download_selected() {
    const ml::ModelEntry* entry = selected_entry();
    if (entry == nullptr || busy_ || !entry->pinned()) {
        return;
    }
    if (!manager_->licence_accepted(entry->name)) {
        if (!licence_handler_ || !licence_handler_(*entry)) {
            message_->setText(tr("The licence was not accepted; nothing was downloaded."));
            return;
        }
        try {
            manager_->accept_licence(entry->name);
        } catch (const std::exception& error) {
            message_->setText(QString::fromUtf8(error.what()));
            return;
        }
    }
    start(Operation::Download, *entry);
}

void ModelManagerPage::verify_selected() {
    const ml::ModelEntry* entry = selected_entry();
    if (entry == nullptr || busy_) {
        return;
    }
    start(Operation::Verify, *entry);
}

void ModelManagerPage::remove_selected() {
    const ml::ModelEntry* entry = selected_entry();
    if (entry == nullptr || busy_) {
        return;
    }
    if (remove_handler_ && !remove_handler_(*entry)) {
        return;
    }
    try {
        const bool removed = manager_->remove(entry->name);
        const int row = row_of(QString::fromStdString(entry->name));
        set_state(row, State::NotDownloaded);
        message_->setText(removed ? tr("Removed %1.").arg(QString::fromStdString(entry->name))
                                  : tr("Nothing to remove."));
    } catch (const std::exception& error) {
        message_->setText(QString::fromUtf8(error.what()));
    }
}

void ModelManagerPage::start(Operation operation, const ml::ModelEntry& entry) {
    if (worker_.joinable()) {
        worker_.join();  // a previous operation has finished; reap it
    }
    busy_ = true;
    cancel_ = false;
    progress_->setValue(0);
    progress_->setVisible(true);
    message_->clear();
    const QString name = QString::fromStdString(entry.name);
    set_state(row_of(name), State::Downloading);
    update_buttons();

    const std::string model = entry.name;
    worker_ = std::thread([this, operation, model, name]() {
        Progress progress;
        progress.cancelled = [this]() { return cancel_.load(); };
        progress.report = [this, name](const std::string& stage, double fraction) {
            const int percent = static_cast<int>(std::clamp(fraction, 0.0, 1.0) * 100.0);
            const QString stage_text = QString::fromStdString(stage);
            QMetaObject::invokeMethod(
                this,
                [this, percent, stage_text]() {
                    if (busy_) {
                        progress_->setValue(percent);
                        message_->setText(stage_text);
                    }
                },
                Qt::QueuedConnection);
        };
        QString error;
        int status = static_cast<int>(ml::ModelStatus::NotDownloaded);
        try {
            if (operation == Operation::Download) {
                manager_->download(model, progress);
            }
            // Both operations end with a check of the file on disk (the download verified it
            // already; asking again is a cheap read of a cached file).
            status = static_cast<int>(manager_->status(model));
        } catch (const CancelledError&) {
            error = tr("Cancelled.");
        } catch (const std::exception& failure) {
            error = QString::fromUtf8(failure.what());
        }
        QMetaObject::invokeMethod(
            this, [this, name, status, error]() { finish(name, status, error); },
            Qt::QueuedConnection);
    });
}

void ModelManagerPage::finish(const QString& model, int status, const QString& error) {
    busy_ = false;
    progress_->setVisible(false);
    const int row = row_of(model);
    if (!error.isEmpty()) {
        // A failed or cancelled transfer leaves whatever is on disk; show the file's state.
        const bool present = row >= 0 && file_exists(manager_->model_path(model.toStdString()));
        set_state(row, present ? State::Installed : State::Failed);
        message_->setText(error);
    } else {
        State state = State::NotDownloaded;
        switch (static_cast<ml::ModelStatus>(status)) {
            case ml::ModelStatus::Ready: state = State::Ready; break;
            case ml::ModelStatus::Corrupt: state = State::Corrupt; break;
            case ml::ModelStatus::Downloading: state = State::Downloading; break;
            case ml::ModelStatus::NotDownloaded: state = State::NotDownloaded; break;
        }
        set_state(row, state);
        if (state == State::Ready) {
            message_->setText(tr("%1 is ready.").arg(model));
        } else if (state == State::Corrupt) {
            message_->setText(tr("%1: the file does not match the pinned digest.").arg(model));
        } else {
            message_->setText(tr("%1 is not downloaded.").arg(model));
        }
    }
    update_buttons();
    Q_EMIT operation_finished(model, error);
}

}  // namespace alphashape::gui
