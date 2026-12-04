#include "apps/gui/run_script_dialog.hpp"

#include <QDialogButtonBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSettings>
#include <QVBoxLayout>

namespace alphashape::gui {

namespace {
constexpr const char* kLastScriptKey = "scripts/last";
}

QString RunScriptDialog::problem_with(const QString& path) {
    if (path.trimmed().isEmpty()) {
        return tr("Choose a Python script to run.");
    }
    const QFileInfo info(path.trimmed());
    if (!info.exists() || !info.isFile()) {
        return tr("There is no file at %1.").arg(path.trimmed());
    }
    if (info.suffix().compare(QStringLiteral("py"), Qt::CaseInsensitive) != 0) {
        return tr("%1 is not a Python script (.py).").arg(info.fileName());
    }
    return {};
}

RunScriptDialog::RunScriptDialog(QSettings& settings, QWidget* parent)
    : QDialog(parent), settings_(settings) {
    setObjectName(QStringLiteral("runScriptDialog"));
    setWindowTitle(tr("Run Script"));

    auto* layout = new QVBoxLayout(this);
    layout->addWidget(new QLabel(tr("Script:"), this));

    auto* row = new QHBoxLayout();
    path_ = new QLineEdit(this);
    path_->setObjectName(QStringLiteral("runScript.path"));
    path_->setAccessibleName(tr("Script path"));
    path_->setText(settings_.value(QString::fromLatin1(kLastScriptKey)).toString());
    browse_ = new QPushButton(tr("Browse..."), this);
    browse_->setObjectName(QStringLiteral("runScript.browse"));
    row->addWidget(path_, 1);
    row->addWidget(browse_);
    layout->addLayout(row);

    error_ = new QLabel(this);
    error_->setObjectName(QStringLiteral("runScript.error"));
    error_->setWordWrap(true);
    layout->addWidget(error_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Cancel, this);
    buttons->setObjectName(QStringLiteral("runScript.buttons"));
    run_ = buttons->addButton(tr("Run"), QDialogButtonBox::AcceptRole);
    run_->setObjectName(QStringLiteral("runScript.run"));
    run_->setDefault(true);
    layout->addWidget(buttons);

    connect(browse_, &QPushButton::clicked, this, [this]() { browse(); });
    connect(run_, &QPushButton::clicked, this, [this]() { submit(); });
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(path_, &QLineEdit::textChanged, this, [this]() { error_->clear(); });
}

void RunScriptDialog::browse() {
    const QString chosen = QFileDialog::getOpenFileName(
        this, tr("Run Script"), path_->text(), tr("Python scripts (*.py);;All files (*)"));
    if (!chosen.isEmpty()) {
        path_->setText(chosen);
    }
}

bool RunScriptDialog::submit() {
    const QString problem = problem_with(path_->text());
    if (!problem.isEmpty()) {
        error_->setText(problem);
        return false;
    }
    const QString path = QFileInfo(path_->text().trimmed()).absoluteFilePath();
    settings_.setValue(QString::fromLatin1(kLastScriptKey), path);
    Q_EMIT run_requested(path);
    accept();
    return true;
}

}  // namespace alphashape::gui
