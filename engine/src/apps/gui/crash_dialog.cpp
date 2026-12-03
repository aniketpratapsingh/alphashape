#include "apps/gui/crash_dialog.hpp"

#include <utility>

#include <QDesktopServices>
#include <QHBoxLayout>
#include <QLabel>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QUrl>
#include <QVBoxLayout>

namespace alphashape::gui {

CrashDialog::CrashDialog(const QString& what, const QString& log_path, QWidget* parent)
    : QDialog(parent), log_path_(log_path) {
    setObjectName(QStringLiteral("crashDialog"));
    setWindowTitle(tr("Unexpected error"));
    setModal(true);
    resize(520, 300);

    auto* layout = new QVBoxLayout(this);
    auto* heading = new QLabel(
        tr("alphashape hit an unexpected error. Changes made since the last save may be lost."),
        this);
    heading->setObjectName(QStringLiteral("crash.heading"));
    heading->setWordWrap(true);
    layout->addWidget(heading);

    auto* details = new QPlainTextEdit(this);
    details->setObjectName(QStringLiteral("crash.details"));
    details->setReadOnly(true);
    details->setPlainText(what);
    details->setAccessibleName(tr("Error details"));
    layout->addWidget(details, 1);

    auto* where = new QLabel(log_path_.isEmpty()
                                 ? tr("The error log could not be written.")
                                 : tr("A log was saved to %1. Nothing was sent anywhere.")
                                       .arg(log_path_),
                             this);
    where->setObjectName(QStringLiteral("crash.where"));
    where->setWordWrap(true);
    where->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(where);

    auto* row = new QHBoxLayout();
    open_log_ = new QPushButton(tr("Open Log"), this);
    open_log_->setObjectName(QStringLiteral("crash.open_log"));
    open_log_->setEnabled(!log_path_.isEmpty());
    restart_ = new QPushButton(tr("Restart"), this);
    restart_->setObjectName(QStringLiteral("crash.restart"));
    quit_ = new QPushButton(tr("Quit"), this);
    quit_->setObjectName(QStringLiteral("crash.quit"));
    quit_->setDefault(true);
    row->addWidget(open_log_);
    row->addStretch(1);
    row->addWidget(restart_);
    row->addWidget(quit_);
    layout->addLayout(row);

    connect(open_log_, &QPushButton::clicked, this, [this]() {
        if (open_handler_) {
            open_handler_(log_path_);
        } else {
            QDesktopServices::openUrl(QUrl::fromLocalFile(log_path_));
        }
    });
    connect(restart_, &QPushButton::clicked, this, [this]() {
        choice_ = Choice::Restart;
        accept();
    });
    connect(quit_, &QPushButton::clicked, this, [this]() {
        choice_ = Choice::Quit;
        accept();
    });
}

}  // namespace alphashape::gui
