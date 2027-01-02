#include "apps/gui/sample_dialog.hpp"

#include <thread>
#include <utility>

#include <QCloseEvent>
#include <QDir>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMetaObject>
#include <QObject>
#include <QProgressBar>
#include <QPushButton>
#include <QStandardPaths>
#include <QVBoxLayout>

#include "base/platform/env.hpp"
#include "apps/gui/update_checker.hpp"
#include "base/utils/error.hpp"

namespace alphashape::gui {

namespace {

/// Deleted through the event loop, so the worker's last reference never destroys a QObject that
/// belongs to the GUI thread from the wrong thread.
struct LaterDelete {
    template <typename T>
    void operator()(T* object) const {
        object->deleteLater();
    }
};

QString native(const std::filesystem::path& path) {
    return QDir::toNativeSeparators(QString::fromStdString(platform::path_to_utf8(path)));
}

}  // namespace

SampleDialog::SampleDialog(const QString& initial_folder, QWidget* parent)
    : QDialog(parent),
      fetcher_([](const std::filesystem::path& dir, const sample::FetchOptions& options) {
          sample::FetchOptions with_own_release = options;
          with_own_release.own_base_url = sample::own_release_base_url(running_version());
          return sample::fetch_sample(dir, with_own_release);
      }),
      relay_(new SampleRelay, LaterDelete{}),
      cancel_flag_(std::make_shared<std::atomic<bool>>(false)) {
    setObjectName(QStringLiteral("sampleDialog"));
    setWindowTitle(tr("Try the Sample Project"));
    setModal(true);
    build_ui();
    folder_edit_->setText(QDir::toNativeSeparators(initial_folder));

    connect(relay_.get(), &SampleRelay::progress, this, [this](int generation, qint64 got, qint64 total) {
        if (generation == generation_) {
            on_progress(got, total);
        }
    });
    connect(relay_.get(), &SampleRelay::finished, this,
            [this](int generation, bool ok, const QStringList& photos, const QString& root,
                   bool cancelled, const QString& error) {
                if (generation == generation_) {
                    on_finished(ok, photos, root, cancelled, error);
                }
            });
}

SampleDialog::~SampleDialog() {
    // The worker may outlive the dialog by a moment; it only touches the relay and the flag.
    cancel_flag_->store(true);
}

QString SampleDialog::default_folder() {
    QString base = QStandardPaths::writableLocation(QStandardPaths::AppLocalDataLocation);
    if (base.isEmpty()) {
        base = QStandardPaths::writableLocation(QStandardPaths::HomeLocation);
    }
    return QDir(base).filePath(QStringLiteral("sample-projects"));
}

void SampleDialog::set_fetcher(Fetcher fetcher) { fetcher_ = std::move(fetcher); }

void SampleDialog::set_browse_handler(BrowseHandler handler) { browse_handler_ = std::move(handler); }

QString SampleDialog::folder() const {
    return QDir::fromNativeSeparators(folder_edit_->text().trimmed());
}

void SampleDialog::build_ui() {
    auto* layout = new QVBoxLayout(this);

    auto* intro = new QLabel(
        tr("This downloads 18 real drone photographs (about 70 MB) from this version's "
           "alphashape release (or the newest one), checks them against that release's SHA256SUMS and unpacks them, then starts "
           "a project with them.\n\n"
           "The photographs are from OpenDroneMap's Brighton Beach sample, published under the "
           "BSD 2-Clause licence; the licence text is unpacked with them. Nothing is downloaded "
           "until you press Download."),
        this);
    intro->setObjectName(QStringLiteral("sample.intro"));
    intro->setWordWrap(true);
    layout->addWidget(intro);

    auto* row = new QHBoxLayout();
    auto* label = new QLabel(tr("Save to:"), this);
    folder_edit_ = new QLineEdit(this);
    folder_edit_->setObjectName(QStringLiteral("sample.folder"));
    label->setBuddy(folder_edit_);
    browse_ = new QPushButton(tr("Browse..."), this);
    browse_->setObjectName(QStringLiteral("sample.browse"));
    connect(browse_, &QPushButton::clicked, this, &SampleDialog::on_browse);
    row->addWidget(label);
    row->addWidget(folder_edit_, 1);
    row->addWidget(browse_);
    layout->addLayout(row);

    progress_ = new QProgressBar(this);
    progress_->setObjectName(QStringLiteral("sample.progress"));
    progress_->setRange(0, 100);
    progress_->setVisible(false);
    layout->addWidget(progress_);

    status_ = new QLabel(this);
    status_->setObjectName(QStringLiteral("sample.status"));
    status_->setWordWrap(true);
    status_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    status_->setVisible(false);
    layout->addWidget(status_);

    auto* buttons = new QHBoxLayout();
    buttons->addStretch(1);
    cancel_ = new QPushButton(tr("Cancel"), this);
    cancel_->setObjectName(QStringLiteral("sample.cancel"));
    connect(cancel_, &QPushButton::clicked, this, &SampleDialog::reject);
    download_ = new QPushButton(tr("Download"), this);
    download_->setObjectName(QStringLiteral("sample.download"));
    download_->setDefault(true);
    connect(download_, &QPushButton::clicked, this, &SampleDialog::start);
    buttons->addWidget(cancel_);
    buttons->addWidget(download_);
    layout->addLayout(buttons);

    setMinimumWidth(480);
}

void SampleDialog::set_running(bool running) {
    running_ = running;
    download_->setEnabled(!running);
    browse_->setEnabled(!running);
    folder_edit_->setEnabled(!running);
    progress_->setVisible(running);
    if (running) {
        progress_->setRange(0, 0);  // busy until the size is known
    }
}

void SampleDialog::start() {
    if (running_) {
        return;
    }
    const QString target = folder();
    if (target.isEmpty()) {
        status_->setText(tr("Choose a folder to save the sample in."));
        status_->setVisible(true);
        return;
    }
    status_->setText(tr("Downloading..."));
    status_->setVisible(true);
    photos_.clear();
    root_.clear();
    ++generation_;
    cancel_flag_ = std::make_shared<std::atomic<bool>>(false);
    set_running(true);

    const int generation = generation_;
    const std::shared_ptr<SampleRelay> relay = relay_;
    const std::shared_ptr<std::atomic<bool>> cancel = cancel_flag_;
    const Fetcher fetcher = fetcher_;
    const std::filesystem::path path = platform::path_from_utf8(target.toStdString());

    auto work = [=]() {
        sample::FetchOptions options;
        options.cancelled = [cancel]() { return cancel->load(); };
        int last_percent = -1;
        options.progress = [&](std::uint64_t received, std::uint64_t total) {
            const int percent = total == 0 ? -1 : static_cast<int>(received * 100U / total);
            if (percent == last_percent && total != 0) {
                return;
            }
            last_percent = percent;
            Q_EMIT relay->progress(generation, static_cast<qint64>(received),
                                   static_cast<qint64>(total));
        };
        bool ok = false;
        bool cancelled = false;
        QStringList photos;
        QString root;
        QString error;
        try {
            const sample::Extracted result = fetcher(path, options);
            for (const std::filesystem::path& photo : result.photos) {
                photos.push_back(native(photo));
            }
            root = native(result.root);
            ok = true;
        } catch (const CancelledError&) {
            cancelled = true;
        } catch (const std::exception& e) {
            error = QString::fromUtf8(e.what());
        }
        Q_EMIT relay->finished(generation, ok, photos, root, cancelled, error);
    };
    std::thread worker(work);
    worker.detach();
}

void SampleDialog::on_progress(qint64 received, qint64 total) {
    if (!running_) {
        return;
    }
    if (total > 0) {
        progress_->setRange(0, 100);
        progress_->setValue(static_cast<int>(received * 100 / total));
        status_->setText(tr("Downloading... %1 of %2 MB")
                             .arg(received / (1024 * 1024))
                             .arg(total / (1024 * 1024)));
    } else {
        status_->setText(tr("Downloading... %1 MB").arg(received / (1024 * 1024)));
    }
}

void SampleDialog::on_finished(bool ok, const QStringList& unpacked, const QString& root,
                               bool cancelled, const QString& error) {
    set_running(false);
    if (ok) {
        photos_ = unpacked;
        root_ = root;
        status_->setText(tr("Unpacked %1 photographs into %2.").arg(unpacked.size()).arg(root));
        accept();
        return;
    }
    if (cancelled) {
        status_->setText(tr("Cancelled. Nothing was kept."));
        return;
    }
    download_->setText(tr("Try again"));
    status_->setText(error.isEmpty() ? tr("The sample could not be downloaded.") : error);
    status_->setVisible(true);
}

void SampleDialog::on_browse() {
    const QString current = folder();
    QString chosen;
    if (browse_handler_) {
        chosen = browse_handler_(current);
    } else {
        chosen = QFileDialog::getExistingDirectory(this, tr("Save the sample project in"), current);
    }
    if (!chosen.isEmpty()) {
        folder_edit_->setText(QDir::toNativeSeparators(chosen));
    }
}

void SampleDialog::request_cancel() {
    if (running_) {
        cancel_flag_->store(true);
        status_->setText(tr("Cancelling..."));
    }
}

void SampleDialog::reject() {
    // A running transfer is cancelled; the dialog closes either way. The worker finishes on its
    // own and its signal finds nobody listening.
    if (running_) {
        request_cancel();
        ++generation_;
        running_ = false;
    }
    QDialog::reject();
}

void SampleDialog::closeEvent(QCloseEvent* event) {
    if (running_) {
        request_cancel();
        ++generation_;
        running_ = false;
    }
    QDialog::closeEvent(event);
}

}  // namespace alphashape::gui
