#include "apps/gui/shortcuts_editor.hpp"

#include <algorithm>

#include <QAction>
#include <QDialogButtonBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QKeySequenceEdit>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QSettings>
#include <QTableView>
#include <QVBoxLayout>
#include <QVariant>

namespace alphashape::gui {

namespace {

constexpr const char* kDefaultProperty = "alphashape.default_shortcut";
constexpr const char* kUnbound = "none";

QString clean_label(const QString& text) {
    QString label = text;
    label.remove(QLatin1Char('&'));
    if (label.endsWith(QStringLiteral("..."))) {
        label.chop(3);
    }
    return label.trimmed();
}

/// The binding stored for `id`: nullopt-like (valid = false) when none is stored or the stored
/// text is unreadable.
struct Stored {
    bool present = false;
    QKeySequence sequence;
};

Stored read_stored(const QSettings& settings, const QString& id) {
    Stored stored;
    const QString key = ShortcutTable::settings_key(id);
    if (!settings.contains(key)) {
        return stored;
    }
    const QVariant raw = settings.value(key);
    if (!raw.canConvert<QString>() || raw.metaType().id() == QMetaType::QStringList) {
        return stored;
    }
    const QString text = raw.toString().trimmed();
    if (text.compare(QLatin1String(kUnbound), Qt::CaseInsensitive) == 0) {
        stored.present = true;
        return stored;
    }
    // Validity rule: the editor can only produce a single chord, and the text it writes is
    // exactly what QKeySequence prints for that chord. So a stored binding is accepted only if
    // it parses to one chord, contains no unknown key, and prints back to the stored text
    // (ignoring case and spaces). Garbage such as "@@@" either parses to something else or
    // fails the round trip; the command then keeps its default.
    const QKeySequence parsed = QKeySequence::fromString(text, QKeySequence::PortableText);
    if (parsed.count() != 1 || parsed[0].key() == Qt::Key_unknown) {
        return stored;
    }
    const auto normal = [](QString t) { return t.remove(QLatin1Char(' ')).toLower(); };
    if (normal(parsed.toString(QKeySequence::PortableText)) != normal(text)) {
        return stored;
    }
    stored.present = true;
    stored.sequence = parsed;
    return stored;
}

QKeySequence default_of(QAction* action) {
    const QVariant remembered = action->property(kDefaultProperty);
    if (remembered.isValid()) {
        return remembered.value<QKeySequence>();
    }
    const QKeySequence current = action->shortcut();
    action->setProperty(kDefaultProperty, QVariant::fromValue(current));
    return current;
}

}  // namespace

QString ShortcutTable::settings_key(const QString& id) {
    return QStringLiteral("shortcuts/") + id;
}

bool ShortcutTable::is_command(const QAction* action) {
    if (action == nullptr || action->isSeparator()) {
        return false;
    }
    const QString name = action->objectName();
    return name.startsWith(QStringLiteral("action.")) &&
           !name.startsWith(QStringLiteral("action.file.recent."));
}

int ShortcutTable::apply_saved(QWidget* root, const QSettings& settings) {
    int customized = 0;
    const QList<QAction*> actions = root->findChildren<QAction*>();
    for (QAction* action : actions) {
        if (!is_command(action)) {
            continue;
        }
        const QKeySequence fallback = default_of(action);
        const Stored stored = read_stored(settings, action->objectName());
        const QKeySequence wanted = stored.present ? stored.sequence : fallback;
        if (action->shortcut() != wanted) {
            action->setShortcut(wanted);
        }
        if (wanted != fallback) {
            ++customized;
        }
    }
    return customized;
}

ShortcutTable::ShortcutTable(QWidget* root, QSettings& settings, QObject* parent)
    : QAbstractTableModel(parent), settings_(settings) {
    apply_saved(root, settings_);
    const QList<QAction*> actions = root->findChildren<QAction*>();
    for (QAction* action : actions) {
        if (!is_command(action)) {
            continue;
        }
        const bool known = std::any_of(commands_.begin(), commands_.end(),
                                       [&](const ShortcutCommand& c) {
                                           return c.id == action->objectName();
                                       });
        if (known) {
            continue;
        }
        ShortcutCommand command;
        command.id = action->objectName();
        command.label = clean_label(action->text());
        if (command.label.isEmpty()) {
            command.label = command.id;
        }
        command.default_sequence = default_of(action);
        command.sequence = action->shortcut();
        command.action = action;
        commands_.append(command);
    }
    std::sort(commands_.begin(), commands_.end(),
              [](const ShortcutCommand& a, const ShortcutCommand& b) { return a.id < b.id; });
}

int ShortcutTable::row_of(const QString& id) const {
    for (int row = 0; row < static_cast<int>(commands_.size()); ++row) {
        if (commands_.at(row).id == id) {
            return row;
        }
    }
    return -1;
}

QStringList ShortcutTable::commands_using(const QKeySequence& sequence,
                                          const QString& exclude_id) const {
    QStringList labels;
    if (sequence.isEmpty()) {
        return labels;
    }
    for (const ShortcutCommand& command : commands_) {
        if (command.id != exclude_id && command.sequence == sequence) {
            labels << command.label;
        }
    }
    return labels;
}

QStringList ShortcutTable::conflicts(int row) const {
    if (row < 0 || row >= static_cast<int>(commands_.size())) {
        return {};
    }
    const ShortcutCommand& command = commands_.at(row);
    return commands_using(command.sequence, command.id);
}

QStringList ShortcutTable::conflicting_ids() const {
    QStringList ids;
    for (int row = 0; row < static_cast<int>(commands_.size()); ++row) {
        if (!conflicts(row).isEmpty()) {
            ids << commands_.at(row).id;
        }
    }
    return ids;
}

bool ShortcutTable::is_customized(int row) const {
    const ShortcutCommand& command = commands_.at(row);
    return command.sequence != command.default_sequence;
}

void ShortcutTable::changed_rows() {
    // A change can start or end a conflict on any other row, so refresh them all.
    if (!commands_.isEmpty()) {
        Q_EMIT dataChanged(index(0, 0), index(static_cast<int>(commands_.size()) - 1,
                                              ColumnCount - 1));
    }
}

QStringList ShortcutTable::set_sequence(int row, const QKeySequence& sequence) {
    if (row < 0 || row >= static_cast<int>(commands_.size())) {
        return {};
    }
    ShortcutCommand& command = commands_[row];
    command.sequence = sequence;
    if (command.action != nullptr) {
        command.action->setShortcut(sequence);
    }
    const QString key = settings_key(command.id);
    if (sequence == command.default_sequence) {
        settings_.remove(key);
    } else if (sequence.isEmpty()) {
        settings_.setValue(key, QString::fromLatin1(kUnbound));
    } else {
        settings_.setValue(key, sequence.toString(QKeySequence::PortableText));
    }
    settings_.sync();
    changed_rows();
    return commands_using(sequence, command.id);
}

void ShortcutTable::reset(int row) {
    if (row < 0 || row >= static_cast<int>(commands_.size())) {
        return;
    }
    set_sequence(row, commands_.at(row).default_sequence);
}

void ShortcutTable::reset_all() {
    for (int row = 0; row < static_cast<int>(commands_.size()); ++row) {
        reset(row);
    }
}

int ShortcutTable::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : static_cast<int>(commands_.size());
}

int ShortcutTable::columnCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : static_cast<int>(ColumnCount);
}

QVariant ShortcutTable::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() >= static_cast<int>(commands_.size())) {
        return {};
    }
    const ShortcutCommand& command = commands_.at(index.row());
    if (role == kIdRole) {
        return command.id;
    }
    if (role == Qt::ToolTipRole) {
        return command.id;
    }
    if (role != Qt::DisplayRole) {
        return {};
    }
    switch (index.column()) {
        case LabelColumn:
            return command.label;
        case ShortcutColumn:
            return command.sequence.toString(QKeySequence::NativeText);
        case DefaultColumn:
            return command.default_sequence.toString(QKeySequence::NativeText);
        case ConflictColumn: {
            const QStringList clashes = conflicts(index.row());
            return clashes.isEmpty() ? QString() : tr("Also: %1").arg(clashes.join(tr(", ")));
        }
        default:
            return {};
    }
}

QVariant ShortcutTable::headerData(int section, Qt::Orientation orientation, int role) const {
    if (orientation != Qt::Horizontal || role != Qt::DisplayRole) {
        return {};
    }
    switch (section) {
        case LabelColumn:
            return tr("Command");
        case ShortcutColumn:
            return tr("Shortcut");
        case DefaultColumn:
            return tr("Default");
        case ConflictColumn:
            return tr("Conflict");
        default:
            return {};
    }
}

// --- ShortcutsEditor ---------------------------------------------------------------------

ShortcutsEditor::ShortcutsEditor(QWidget* root, QSettings& settings, QWidget* parent)
    : QDialog(parent) {
    setObjectName(QStringLiteral("shortcutsEditor"));
    setWindowTitle(tr("Keyboard Shortcuts"));
    resize(640, 480);

    table_ = new ShortcutTable(root, settings, this);
    proxy_ = new QSortFilterProxyModel(this);
    proxy_->setSourceModel(table_);
    proxy_->setFilterCaseSensitivity(Qt::CaseInsensitive);
    proxy_->setFilterKeyColumn(-1);  // any column: label, binding, default

    auto* layout = new QVBoxLayout(this);
    filter_ = new QLineEdit(this);
    filter_->setObjectName(QStringLiteral("shortcuts.filter"));
    filter_->setPlaceholderText(tr("Filter commands"));
    filter_->setClearButtonEnabled(true);
    filter_->setAccessibleName(tr("Filter commands"));
    layout->addWidget(filter_);

    view_ = new QTableView(this);
    view_->setObjectName(QStringLiteral("shortcuts.table"));
    view_->setAccessibleName(tr("Commands and their shortcuts"));
    view_->setModel(proxy_);
    view_->setSelectionBehavior(QAbstractItemView::SelectRows);
    view_->setSelectionMode(QAbstractItemView::SingleSelection);
    view_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    view_->horizontalHeader()->setStretchLastSection(true);
    view_->horizontalHeader()->setSectionResizeMode(ShortcutTable::LabelColumn,
                                                    QHeaderView::Stretch);
    view_->verticalHeader()->hide();
    view_->setSortingEnabled(false);
    layout->addWidget(view_, 1);

    auto* row = new QHBoxLayout();
    edit_ = new QKeySequenceEdit(this);
    edit_->setObjectName(QStringLiteral("shortcuts.edit"));
    edit_->setMaximumSequenceLength(1);
    edit_->setAccessibleName(tr("New shortcut"));
    row->addWidget(edit_, 1);
    assign_ = new QPushButton(tr("Assign"), this);
    assign_->setObjectName(QStringLiteral("shortcuts.assign"));
    clear_ = new QPushButton(tr("Unbind"), this);
    clear_->setObjectName(QStringLiteral("shortcuts.unbind"));
    reset_ = new QPushButton(tr("Reset"), this);
    reset_->setObjectName(QStringLiteral("shortcuts.reset"));
    reset_all_ = new QPushButton(tr("Reset All"), this);
    reset_all_->setObjectName(QStringLiteral("shortcuts.reset_all"));
    row->addWidget(assign_);
    row->addWidget(clear_);
    row->addWidget(reset_);
    row->addWidget(reset_all_);
    layout->addLayout(row);

    conflict_ = new QLabel(this);
    conflict_->setObjectName(QStringLiteral("shortcuts.conflict"));
    conflict_->setWordWrap(true);
    layout->addWidget(conflict_);

    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Close, this);
    buttons->setObjectName(QStringLiteral("shortcuts.buttons"));
    layout->addWidget(buttons);
    connect(buttons, &QDialogButtonBox::rejected, this, &QDialog::accept);

    connect(filter_, &QLineEdit::textChanged, proxy_, &QSortFilterProxyModel::setFilterFixedString);
    connect(view_->selectionModel(), &QItemSelectionModel::currentRowChanged, this,
            [this]() { on_selection_changed(); });
    connect(edit_, &QKeySequenceEdit::keySequenceChanged, this,
            [this]() { update_conflict_hint(); });
    connect(assign_, &QPushButton::clicked, this, [this]() { assign_current(); });
    connect(clear_, &QPushButton::clicked, this, [this]() {
        const int source = current_source_row();
        if (source >= 0) {
            table_->set_sequence(source, QKeySequence());
            edit_->clear();
            update_conflict_hint();
        }
    });
    connect(reset_, &QPushButton::clicked, this, [this]() {
        const int source = current_source_row();
        if (source >= 0) {
            table_->reset(source);
            edit_->setKeySequence(table_->command(source).sequence);
            update_conflict_hint();
        }
    });
    connect(reset_all_, &QPushButton::clicked, this, [this]() {
        table_->reset_all();
        edit_->clear();
        update_conflict_hint();
    });
    connect(table_, &QAbstractItemModel::dataChanged, this, [this]() { update_conflict_hint(); });
    on_selection_changed();
}

int ShortcutsEditor::current_source_row() const {
    const QModelIndex current = view_->currentIndex();
    if (!current.isValid()) {
        return -1;
    }
    return proxy_->mapToSource(current).row();
}

bool ShortcutsEditor::select_command(const QString& id) {
    filter_->clear();
    const int source = table_->row_of(id);
    if (source < 0) {
        return false;
    }
    const QModelIndex proxy_index = proxy_->mapFromSource(table_->index(source, 0));
    if (!proxy_index.isValid()) {
        return false;
    }
    view_->setCurrentIndex(proxy_index);
    view_->selectRow(proxy_index.row());
    return true;
}

void ShortcutsEditor::on_selection_changed() {
    const int source = current_source_row();
    const bool has = source >= 0;
    edit_->setEnabled(has);
    assign_->setEnabled(has);
    clear_->setEnabled(has);
    reset_->setEnabled(has);
    if (has) {
        edit_->setKeySequence(table_->command(source).sequence);
    } else {
        edit_->clear();
    }
    update_conflict_hint();
}

void ShortcutsEditor::assign_current() {
    const int source = current_source_row();
    if (source < 0) {
        return;
    }
    table_->set_sequence(source, edit_->keySequence());
    update_conflict_hint();
}

void ShortcutsEditor::update_conflict_hint() {
    const int source = current_source_row();
    if (source < 0) {
        conflict_->clear();
        return;
    }
    const QString id = table_->command(source).id;
    const QKeySequence typed = edit_->keySequence();
    const QStringList clashes = table_->commands_using(typed, id);
    if (clashes.isEmpty()) {
        conflict_->clear();
        return;
    }
    conflict_->setText(tr("%1 is also used by: %2. Both keep the shortcut until you change one.")
                           .arg(typed.toString(QKeySequence::NativeText), clashes.join(tr(", "))));
}

}  // namespace alphashape::gui
