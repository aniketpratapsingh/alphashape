#include "apps/gui/help_browser.hpp"

#include <QCoreApplication>
#include <QDesktopServices>
#include <QDir>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QTextBrowser>
#include <QToolButton>
#include <QUrl>
#include <QVBoxLayout>

namespace alphashape::gui {

namespace {

constexpr const char* kRepositoryUrl = "https://github.com/aniketpratapsingh/alphashape";

/// The page to open in `dir`, or "" when it has none of the usual front pages.
QString front_page(const QDir& dir) {
    for (const char* name : {"index.html", "README.md"}) {
        if (dir.exists(QString::fromLatin1(name))) {
            return dir.filePath(QString::fromLatin1(name));
        }
    }
    return {};
}

}  // namespace

QStringList HelpBrowser::candidate_folders() {
    QStringList folders;
    const QString env = QString::fromLocal8Bit(qgetenv("ALPHASHAPE_DOCS_DIR"));
    if (!env.isEmpty()) {
        folders << env;
    }
    if (QCoreApplication::instance() != nullptr) {
        const QDir app_dir(QCoreApplication::applicationDirPath());
        folders << app_dir.filePath(QStringLiteral("doc/html"))
                << app_dir.filePath(QStringLiteral("../share/alphashape/doc/html"));
        // The source tree: engine/docs beside or above the executable (build-*/bin/...).
        QDir walk = app_dir;
        for (int depth = 0; depth < 7; ++depth) {
            folders << walk.filePath(QStringLiteral("engine/docs"));
            if (!walk.cdUp()) {
                break;
            }
        }
    }
    return folders;
}

HelpBrowser::Contents HelpBrowser::find_contents() {
    for (const QString& folder : candidate_folders()) {
        const QDir dir(folder);
        if (!dir.exists()) {
            continue;
        }
        const QString page = front_page(dir);
        if (!page.isEmpty()) {
            return {QDir::cleanPath(dir.absolutePath()), QDir::cleanPath(page)};
        }
        if (!dir.entryList({QStringLiteral("*.md"), QStringLiteral("*.html")}, QDir::Files)
                 .isEmpty()) {
            return {QDir::cleanPath(dir.absolutePath()), QString()};
        }
    }
    return {};
}

HelpBrowser::HelpBrowser(QWidget* parent) : QDialog(parent) {
    setObjectName(QStringLiteral("helpBrowser"));
    setWindowTitle(tr("alphashape Help"));
    setModal(false);
    resize(760, 560);

    auto* layout = new QVBoxLayout(this);
    auto* bar = new QHBoxLayout();
    back_ = new QToolButton(this);
    back_->setObjectName(QStringLiteral("help.back"));
    back_->setText(tr("Back"));
    forward_ = new QToolButton(this);
    forward_->setObjectName(QStringLiteral("help.forward"));
    forward_->setText(tr("Forward"));
    home_ = new QToolButton(this);
    home_->setObjectName(QStringLiteral("help.home"));
    home_->setText(tr("Contents"));
    bar->addWidget(back_);
    bar->addWidget(forward_);
    bar->addWidget(home_);
    bar->addStretch(1);
    layout->addLayout(bar);

    browser_ = new QTextBrowser(this);
    browser_->setObjectName(QStringLiteral("help.browser"));
    browser_->setAccessibleName(tr("Documentation"));
    browser_->setOpenLinks(false);
    layout->addWidget(browser_, 1);

    back_->setEnabled(false);
    forward_->setEnabled(false);
    connect(back_, &QToolButton::clicked, browser_, &QTextBrowser::backward);
    connect(forward_, &QToolButton::clicked, browser_, &QTextBrowser::forward);
    connect(home_, &QToolButton::clicked, this, [this]() {
        if (home_contents_.found()) {
            show_contents(home_contents_);
        }
    });
    connect(browser_, &QTextBrowser::backwardAvailable, back_, &QToolButton::setEnabled);
    connect(browser_, &QTextBrowser::forwardAvailable, forward_, &QToolButton::setEnabled);
    connect(browser_, &QTextBrowser::anchorClicked, this, [this](const QUrl& url) {
        if (url.scheme() == QLatin1String("http") || url.scheme() == QLatin1String("https")) {
            QDesktopServices::openUrl(url);
            return;
        }
        const QUrl target = url.isRelative() && !directory_.isEmpty()
                                ? QUrl::fromLocalFile(QDir(directory_).filePath(url.path()))
                                : url;
        browser_->setSource(target);
    });
}

bool HelpBrowser::show_contents() { return show_contents(find_contents()); }

bool HelpBrowser::show_contents(const Contents& contents) {
    if (!contents.found()) {
        show_not_found();
        return false;
    }
    directory_ = contents.directory;
    home_contents_ = contents;
    browser_->setSearchPaths({contents.directory});
    if (!contents.page.isEmpty()) {
        browser_->setSource(QUrl::fromLocalFile(contents.page));
        return true;
    }
    // No front page: list the documents in the folder.
    const QDir dir(contents.directory);
    QString markdown = tr("# Documentation\n\n");
    const QStringList files =
        dir.entryList({QStringLiteral("*.md"), QStringLiteral("*.html")}, QDir::Files, QDir::Name);
    for (const QString& file : files) {
        markdown += QStringLiteral("- [%1](%2)\n")
                        .arg(file, QUrl::fromLocalFile(dir.filePath(file)).toString());
    }
    browser_->setMarkdown(markdown);
    return true;
}

void HelpBrowser::show_not_found() {
    directory_.clear();
    home_contents_ = {};
    browser_->setMarkdown(
        tr("# Documentation not found\n\nThis installation has no documentation folder. "
           "The documentation lives in the project repository:\n\n%1\n")
            .arg(QString::fromLatin1(kRepositoryUrl)));
}

}  // namespace alphashape::gui
