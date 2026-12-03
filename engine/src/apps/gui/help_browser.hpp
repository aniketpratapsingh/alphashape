#pragma once

// Help > Contents: the bundled documentation in a window of its own (GUI-44).
//
// Search order for the contents page:
//   1. a folder named by ALPHASHAPE_DOCS_DIR (index.html or README.md in it)
//   2. doc/html/index.html beside the executable, then ../share/alphashape/doc/html
//      (what an installed build ships)
//   3. engine/docs/ of the source tree, found by walking up from the executable
//      (README.md; when a folder has none, an index generated from its .md files)
// No network is involved: when nothing is found the window says so and names the repository.

#include <QDialog>
#include <QString>
#include <QStringList>

class QTextBrowser;
class QToolButton;

namespace alphashape::gui {

class HelpBrowser : public QDialog {
    Q_OBJECT

public:
    /// Where the documentation was found.
    struct Contents {
        QString directory;  ///< the documentation folder ("" when nothing was found)
        QString page;       ///< the page to open first; "" with a non-empty directory = generate
        bool found() const { return !directory.isEmpty(); }
    };

    explicit HelpBrowser(QWidget* parent = nullptr);

    /// Folders the search looks in, in order (existing or not).
    static QStringList candidate_folders();
    /// The first folder that holds documentation.
    static Contents find_contents();

    /// Open the contents page; false (and a "not found" page) when there is none.
    bool show_contents();
    /// Open `contents` explicitly (tests).
    bool show_contents(const Contents& contents);

    QTextBrowser* browser() const { return browser_; }
    /// The folder the current page came from ("" before show_contents()).
    const QString& directory() const { return directory_; }

private:
    void show_not_found();

    QTextBrowser* browser_ = nullptr;
    QToolButton* back_ = nullptr;
    QToolButton* forward_ = nullptr;
    QToolButton* home_ = nullptr;
    QString directory_;
    Contents home_contents_;
};

}  // namespace alphashape::gui
