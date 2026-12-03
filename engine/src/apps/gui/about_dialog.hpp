#pragma once

// The About box: version, licence, the toolkit it is built with and where the project lives.
// A dialog of its own (not QMessageBox::about) so it can carry selectable text, a link and the
// bundled-font licences, and so a test can open it without a platform message box.

#include <QDialog>
#include <QString>

class QLabel;
class QPushButton;
class QTextBrowser;

namespace alphashape::gui {

class AboutDialog : public QDialog {
    Q_OBJECT

public:
    /// `summary` is the plain-text body (MainWindow::about_text()); `licences` the third-party
    /// notice shown under it.
    AboutDialog(const QString& version, const QString& summary, QWidget* parent = nullptr);

    QLabel* title_label() const { return title_; }
    QTextBrowser* body() const { return body_; }
    QTextBrowser* licences() const { return licences_; }

    /// The third-party licence notice (fonts and toolkit) shown in the dialog.
    static QString third_party_notice();

private:
    QLabel* title_ = nullptr;
    QTextBrowser* body_ = nullptr;
    QTextBrowser* licences_ = nullptr;
};

}  // namespace alphashape::gui
