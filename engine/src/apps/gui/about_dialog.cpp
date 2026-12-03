#include "apps/gui/about_dialog.hpp"

#include <QDialogButtonBox>
#include <QLabel>
#include <QTextBrowser>
#include <QVBoxLayout>

namespace alphashape::gui {

QString AboutDialog::third_party_notice() {
    return tr("Third-party components\n\n"
              "Qt (LGPL-3), linked dynamically; its libraries can be replaced by your own build.\n"
              "Inter and JetBrains Mono fonts: SIL Open Font License 1.1 (the licence texts "
              "ship with the application).");
}

AboutDialog::AboutDialog(const QString& version, const QString& summary, QWidget* parent)
    : QDialog(parent) {
    setObjectName(QStringLiteral("aboutDialog"));
    setWindowTitle(tr("About alphashape"));
    resize(480, 420);

    auto* layout = new QVBoxLayout(this);
    title_ = new QLabel(tr("alphashape %1").arg(version), this);
    title_->setObjectName(QStringLiteral("about.title"));
    QFont title_font = title_->font();
    title_font.setBold(true);
    title_font.setPointSizeF(title_font.pointSizeF() * 1.4);
    title_->setFont(title_font);
    layout->addWidget(title_);

    body_ = new QTextBrowser(this);
    body_->setObjectName(QStringLiteral("about.body"));
    body_->setOpenExternalLinks(true);
    body_->setAccessibleName(tr("About alphashape"));
    body_->setPlainText(summary);
    layout->addWidget(body_, 2);

    licences_ = new QTextBrowser(this);
    licences_->setObjectName(QStringLiteral("about.licences"));
    licences_->setAccessibleName(tr("Third-party licences"));
    licences_->setPlainText(third_party_notice());
    layout->addWidget(licences_, 1);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    buttons->setObjectName(QStringLiteral("about.buttons"));
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::accept);
    layout->addWidget(buttons);
}

}  // namespace alphashape::gui
