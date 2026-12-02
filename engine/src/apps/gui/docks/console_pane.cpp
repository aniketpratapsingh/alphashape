#include "apps/gui/docks/console_pane.hpp"

#include <QFontDatabase>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QPalette>
#include <QScrollBar>
#include <QTabWidget>
#include <QTextCharFormat>
#include <QTextCursor>
#include <QVBoxLayout>

#include "apps/gui/app.hpp"
#include "apps/gui/theme/theme.hpp"

namespace alphashape::gui {

// --- ConsoleInput ---------------------------------------------------------------------------

ConsoleInput::ConsoleInput(QWidget* parent) : QLineEdit(parent) {
    setObjectName(QStringLiteral("console.input"));
    setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    setClearButtonEnabled(false);
}

void ConsoleInput::remember(const QString& line) {
    if (!line.trimmed().isEmpty() && (history_.isEmpty() || history_.last() != line)) {
        history_.append(line);
        while (history_.size() > kMaxHistory) {
            history_.removeFirst();
        }
    }
    cursor_ = static_cast<int>(history_.size());
    draft_.clear();
}

void ConsoleInput::keyPressEvent(QKeyEvent* event) {
    const int count = static_cast<int>(history_.size());
    if (event->key() == Qt::Key_Up) {
        if (count > 0 && cursor_ > 0) {
            if (cursor_ == count) {
                draft_ = text();  // keep what was being typed for the way back down
            }
            --cursor_;
            setText(history_.at(cursor_));
        }
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Down) {
        if (cursor_ < count) {
            ++cursor_;
            setText(cursor_ == count ? draft_ : history_.at(cursor_));
        }
        event->accept();
        return;
    }
    QLineEdit::keyPressEvent(event);
}

// --- ConsolePane ----------------------------------------------------------------------------

ConsolePane::ConsolePane(GuiApp& app, QWidget* parent) : QWidget(parent), app_(app) {
    setObjectName(QStringLiteral("pane.console"));

    auto* layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(0);

    tabs_ = new QTabWidget(this);
    tabs_->setObjectName(QStringLiteral("console.tabs"));
    tabs_->setDocumentMode(true);
    layout->addWidget(tabs_);

    auto* python_tab = new QWidget(tabs_);
    python_tab->setObjectName(QStringLiteral("console.python"));
    auto* tab_layout = new QVBoxLayout(python_tab);
    tab_layout->setContentsMargins(0, 0, 0, 0);
    tab_layout->setSpacing(0);

    output_ = new QPlainTextEdit(python_tab);
    output_->setObjectName(QStringLiteral("console.output"));
    output_->setReadOnly(true);
    output_->setUndoRedoEnabled(false);
    output_->setLineWrapMode(QPlainTextEdit::WidgetWidth);
    output_->setMaximumBlockCount(kMaxLines + 1);
    output_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    tab_layout->addWidget(output_, 1);

    auto* row = new QWidget(python_tab);
    auto* row_layout = new QHBoxLayout(row);
    row_layout->setContentsMargins(6, 3, 6, 3);
    row_layout->setSpacing(6);
    prompt_label_ = new QLabel(QStringLiteral(">>>"), row);
    prompt_label_->setObjectName(QStringLiteral("console.prompt"));
    prompt_label_->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
    row_layout->addWidget(prompt_label_);
    input_ = new ConsoleInput(row);
    row_layout->addWidget(input_, 1);
    tab_layout->addWidget(row);

    tabs_->addTab(python_tab, tr("Python"));

    enabled_ = app_.python_host().available();
    if (!enabled_) {
        // The reason replaces the prompt; the tab stays, disabled, so it is clear the feature
        // exists and why it is off here.
        disabled_ = new QLabel(QString::fromStdString(PythonHost::unavailable_reason()), python_tab);
        disabled_->setObjectName(QStringLiteral("console.disabled"));
        disabled_->setWordWrap(true);
        disabled_->setMargin(8);
        tab_layout->insertWidget(0, disabled_);
        row->setEnabled(false);
        tabs_->setTabEnabled(0, false);
        tabs_->setTabToolTip(0, disabled_->text());
    } else {
        app_.python_host().set_gui_running(true);
        connect(input_, &QLineEdit::returnPressed, this, [this]() {
            const QString line = input_->text();
            input_->clear();
            submit(line);
        });
    }

    // Engine log lines share the output. They arrive on the GUI thread by contract (GuiApp's
    // sink marshals them), so this is a plain slot call.
    connect(&app_, &GuiApp::log_message, this,
            [this](LogLevel level, const QString& text) { append_log(level, text); });
}

ConsolePane::~ConsolePane() {
    if (enabled_) {
        app_.python_host().set_gui_running(false);
    }
}

QString ConsolePane::prompt() const { return prompt_label_->text(); }

QColor ConsolePane::error_colour() const {
    return Theme::status_error(app_.theme().mode());
}

QColor ConsolePane::dim_colour() const {
    return palette().color(QPalette::Disabled, QPalette::Text);
}

void ConsolePane::append_text(const QString& text, const QColor& colour) {
    if (text.isEmpty()) {
        return;
    }
    const bool at_bottom = output_->verticalScrollBar()->value() >=
                           output_->verticalScrollBar()->maximum() - 4;
    QTextCursor cursor(output_->document());
    cursor.movePosition(QTextCursor::End);
    QTextCharFormat format;
    format.setForeground(colour);
    QString line = text;
    if (!line.endsWith(QLatin1Char('\n'))) {
        line += QLatin1Char('\n');
    }
    cursor.insertText(line, format);
    if (at_bottom) {
        output_->verticalScrollBar()->setValue(output_->verticalScrollBar()->maximum());
    }
}

void ConsolePane::append_log(LogLevel level, const QString& text) {
    if (level < LogLevel::Info || level == LogLevel::Off) {
        return;  // debug and trace lines stay in the Log pane
    }
    QString tag;
    QColor colour = dim_colour();
    switch (level) {
        case LogLevel::Warn:
            tag = QStringLiteral("[warn] ");
            colour = Theme::status_warning(app_.theme().mode());
            break;
        case LogLevel::Error:
            tag = QStringLiteral("[error] ");
            colour = error_colour();
            break;
        default:
            tag = QStringLiteral("[info] ");
            break;
    }
    append_text(tag + text, colour);
}

void ConsolePane::print_output(const std::string& out, const std::string& err) {
    append_text(QString::fromStdString(out), palette().color(QPalette::Text));
    append_text(QString::fromStdString(err), error_colour());
}

void ConsolePane::set_busy(bool busy) {
    input_->setEnabled(!busy);
    if (!busy) {
        input_->setFocus();
    }
}

void ConsolePane::submit(const QString& line) {
    if (!enabled_) {
        return;
    }
    if (pending_.isEmpty() && line.trimmed().isEmpty()) {
        return;
    }
    append_text(prompt_label_->text() + QLatin1Char(' ') + line, dim_colour());
    input_->remember(line);
    pending_.append(line);

    PythonHost& host = app_.python_host();
    const std::string source = pending_.join(QLatin1Char('\n')).toStdString() + "\n";
    // A block stays open until an empty line ends it, exactly as at a terminal prompt.
    if (host.needs_more(source)) {
        prompt_label_->setText(QStringLiteral("..."));
        return;
    }
    pending_.clear();
    prompt_label_->setText(QStringLiteral(">>>"));

    set_busy(true);
    const PythonHost::Output result = host.execute(source);
    set_busy(false);
    print_output(result.out, result.err);
    if (result.touched_document) {
        app_.task_changed_document();
    }
}

bool ConsolePane::run_script(const QString& path) {
    if (!enabled_) {
        append_text(QString::fromStdString(PythonHost::unavailable_reason()), error_colour());
        return false;
    }
    append_text(QStringLiteral("run ") + path, dim_colour());
    set_busy(true);
    const PythonHost::Output result = app_.python_host().run_script(path.toStdString());
    set_busy(false);
    print_output(result.out, result.err);
    if (result.touched_document) {
        app_.task_changed_document();
    }
    return result.ok;
}

}  // namespace alphashape::gui
