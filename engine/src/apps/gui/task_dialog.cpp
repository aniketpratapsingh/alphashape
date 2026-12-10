#include "apps/gui/task_dialog.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <exception>
#include <string>
#include <utility>

#include <QCheckBox>
#include <QComboBox>
#include <QDialogButtonBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFont>
#include <QFontDatabase>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QPushButton>
#include <QRegularExpression>
#include <QSettings>
#include <QSignalBlocker>
#include <QSpinBox>
#include <QStyle>
#include <QVBoxLayout>

#include "apps/gui/jobs/estimate.hpp"
#include "base/platform/memory.hpp"
#include "common/core/chunk.hpp"

namespace alphashape::gui {

namespace {

constexpr double kFloatLimit = 1.0e9;
constexpr int kFloatDecimals = 6;

QString q(const std::string& text) { return QString::fromStdString(text); }

bool is_unset(const ParamValue& value) { return std::holds_alternative<std::monostate>(value); }

/// The accepted values of a String parameter: the schema's own list when it declares one,
/// otherwise the words the doc quotes (the older, weaker convention). Empty = free text.
QStringList accepted_values(const ParamSpec& spec) {
    if (spec.type != ParamType::String) {
        return {};
    }
    if (!spec.choices.empty()) {
        QStringList declared;
        declared.reserve(static_cast<int>(spec.choices.size()));
        for (const std::string& choice : spec.choices) {
            declared << q(choice);
        }
        return declared;
    }
    if (!std::holds_alternative<std::string>(spec.default_value)) {
        return {};
    }
    const QStringList scraped = TaskDialog::choices_from_doc(spec.doc);
    return scraped.contains(q(std::get<std::string>(spec.default_value))) ? scraped
                                                                         : QStringList{};
}

bool has_choices(const ParamSpec& spec) { return !accepted_values(spec).isEmpty(); }

/// The inclusive integer bound the schema declares, or `fallback` when it declares none.
int declared_bound(const ParamValue& bound, int fallback) {
    if (const auto* value = std::get_if<std::int64_t>(&bound)) {
        return static_cast<int>(std::clamp<std::int64_t>(*value, INT_MIN, INT_MAX));
    }
    return fallback;
}

/// The power of two closest to `value` (ties round up); at least 1.
int nearest_power_of_two(int value) {
    if (value <= 1) {
        return 1;
    }
    int lower = 1;
    while (lower <= value / 2) {
        lower *= 2;
    }
    const int upper = lower <= INT_MAX / 2 ? lower * 2 : lower;
    return (value - lower) <= (upper - value) ? lower : upper;
}

/// The legal range for a power-of-two parameter: the smallest power of two at or above
/// `lower`, and the largest at or below `upper`.
std::pair<int, int> power_of_two_range(int lower, int upper) {
    // The first legal value at or above `lower`, by doubling from 1 (never by incrementing
    // from `lower`, which would overshoot the bound when no power of two fits between them).
    int low = 1;
    while (low < lower && low <= INT_MAX / 2) {
        low *= 2;
    }
    // The last legal value at or below `upper`. Clear the bits under the highest set one:
    // halving an odd `upper` would not converge on a power of two.
    int high = std::max(1, upper);
    while ((high & (high - 1)) != 0) {
        high &= high - 1;
    }
    return {low, std::max(high, low)};
}

/// A spin box for a parameter whose legal values are the powers of two. stepBy is overridden
/// rather than the value signal watched, because snapping on every change would undo the very
/// step that asked for the next legal value (stepUp from 4 moves to 5, which snaps back to 4).
/// Here the arrows double and halve within the range, and a typed value is snapped when it is
/// committed, so the box only ever holds a power of two.
class PowerOfTwoSpinBox : public QSpinBox {
public:
    explicit PowerOfTwoSpinBox(QWidget* parent) : QSpinBox(parent) {}

    void stepBy(int steps) override {
        int value = this->value();
        for (int i = 0; i < std::abs(steps); ++i) {
            if (steps > 0) {
                if (value > maximum() / 2) {
                    break;
                }
                value *= 2;
            } else {
                if (value <= minimum() || value / 2 < minimum()) {
                    break;
                }
                value /= 2;
            }
        }
        setValue(value);
    }

protected:
    int valueFromText(const QString& text) const override {
        bool ok = false;
        const int typed = text.trimmed().toInt(&ok);
        return ok ? nearest_power_of_two(typed) : value();
    }
};

TaskDialog::EditorKind kind_for(const ParamSpec& spec) {
    switch (spec.type) {
        case ParamType::Bool:
            return TaskDialog::EditorKind::CheckBox;
        case ParamType::Int:
            return TaskDialog::EditorKind::SpinBox;
        case ParamType::Float:
            return TaskDialog::EditorKind::DoubleSpinBox;
        case ParamType::String:
            if (spec.name == "path") {
                return TaskDialog::EditorKind::PathEdit;
            }
            return has_choices(spec) ? TaskDialog::EditorKind::ComboBox
                                     : TaskDialog::EditorKind::LineEdit;
        case ParamType::StringList:
            return TaskDialog::EditorKind::ListEdit;
    }
    return TaskDialog::EditorKind::LineEdit;
}

std::string list_text(const std::vector<std::string>& items) {
    return format_param_value(ParamValue(items));
}

/// True when the parameter has to be filled in before the task can run.
///
/// The schema mostly says so itself (no default at all, or a doc that starts a sentence with
/// "Required"). The exception is the file-path parameter, which has an empty-string default so
/// the schema still type-checks but which most tasks that declare one reject when empty: an
/// empty path would be a guaranteed failure, so it is asked for up front. A task whose `path`
/// doc says "Empty means ..." gives the empty value a meaning (GenerateMasks: the photo's own
/// directory), so there the field stays optional.
bool is_required(const ParamSpec& spec) {
    if (is_unset(spec.default_value)) {
        // A parameter that is only needed for one mode of the task says so in
        // its doc ("leave unset"); the dialog then leaves it optional.
        if (spec.doc.find("leave unset") != std::string::npos) {
            return false;
        }
        return true;
    }
    if (spec.type != ParamType::String) {
        return false;
    }
    if (spec.doc.find("Required") != std::string::npos) {
        return true;
    }
    const auto* text = std::get_if<std::string>(&spec.default_value);
    // A path whose doc says what an empty value means (GenerateMasks: "Empty means the photo's
    // own directory") is optional.
    return spec.name == "path" && text != nullptr && text->empty() &&
           spec.doc.find("Empty means") == std::string::npos;
}

/// A compact wall-time figure for the estimate row.
QString format_estimate_duration(double seconds) {
    if (seconds < 90.0) {
        return QStringLiteral("%1 s").arg(
            QString::number(seconds, 'f', seconds < 10.0 ? 1 : 0));
    }
    const double minutes = seconds / 60.0;
    if (minutes < 90.0) {
        return QStringLiteral("%1 min").arg(
            QString::number(minutes, 'f', minutes < 10.0 ? 1 : 0));
    }
    return QStringLiteral("%1 h").arg(QString::number(minutes / 60.0, 'f', 1));
}

/// Lining tabular figures where Qt has them, a fixed-pitch fallback otherwise,
/// so the numbers do not jitter while a parameter is being dragged.
void apply_tabular_figures(QLabel* label) {
#if QT_VERSION >= QT_VERSION_CHECK(6, 7, 0)
    QFont font = label->font();
    font.setFeature(QFont::Tag("tnum"), 1U);
    label->setFont(font);
#else
    label->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont));
#endif
}

}  // namespace

QString TaskDialog::display_name(const std::string& param) {
    QString text = q(param).replace(QLatin1Char('_'), QLatin1Char(' ')).trimmed();
    if (!text.isEmpty()) {
        text[0] = text[0].toUpper();
    }
    return text;
}

QString TaskDialog::task_title(const std::string& task_name) {
    const QString name = q(task_name);
    QString out;
    for (int i = 0; i < name.size(); ++i) {
        const QChar c = name[i];
        if (i > 0 && c.isUpper()) {
            const bool prev_lower = name[i - 1].isLower() || name[i - 1].isDigit();
            const bool acronym_end =
                name[i - 1].isUpper() && i + 1 < name.size() && name[i + 1].isLower();
            if (prev_lower || acronym_end) {
                out += QLatin1Char(' ');
            }
        }
        out += c;
    }
    return out;
}

QStringList TaskDialog::choices_from_doc(const std::string& doc) {
    static const QRegularExpression quoted(QStringLiteral("([\"'])([A-Za-z][A-Za-z0-9_]*)\\1"));
    QStringList found;
    auto it = quoted.globalMatch(q(doc));
    while (it.hasNext()) {
        const QString word = it.next().captured(2);
        if (!found.contains(word)) {
            found << word;
        }
    }
    return found.size() >= 2 ? found : QStringList{};
}

QString TaskDialog::settings_key(const std::string& task_name, const std::string& param) {
    return QStringLiteral("taskdialog/%1/%2").arg(q(task_name), q(param));
}

TaskDialog::TaskDialog(const std::string& task_name, const TaskRegistry& registry,
                       QSettings& settings, QWidget* parent)
    : QDialog(parent), task_name_(task_name), settings_(settings), registry_(&registry) {
    const TaskEntry& entry = registry.require(task_name);
    setObjectName(QStringLiteral("dialog.task"));
    setWindowTitle(task_title(task_name));
    for (const ParamSpec& spec : entry.schema.specs()) {
        Field field;
        field.spec = spec;
        field.kind = kind_for(spec);
        field.required = is_required(spec);
        fields_.push_back(std::move(field));
    }
    build();
    load_remembered();
    sync_preset();
}

TaskDialog::Field* TaskDialog::find(const std::string& param) {
    for (Field& field : fields_) {
        if (field.spec.name == param) {
            return &field;
        }
    }
    return nullptr;
}

const TaskDialog::Field* TaskDialog::find(const std::string& param) const {
    return const_cast<TaskDialog*>(this)->find(param);
}

void TaskDialog::set_info_line(const QString& text) {
    if (info_label_ == nullptr) {
        return;
    }
    info_label_->setText(text);
    info_label_->setVisible(!text.isEmpty());
}

void TaskDialog::set_destructive(bool on) {
    if (buttons_ == nullptr) {
        return;
    }
    QPushButton* ok = buttons_->button(QDialogButtonBox::Ok);
    if (ok == nullptr) {
        return;
    }
    ok->setProperty("role", on ? QStringLiteral("destructive") : QStringLiteral("primary"));
    ok->style()->unpolish(ok);
    ok->style()->polish(ok);
}

void TaskDialog::build() {
    auto* root = new QVBoxLayout(this);

    info_label_ = new QLabel(this);
    info_label_->setObjectName(QStringLiteral("task.info"));
    info_label_->setProperty("role", QStringLiteral("secondary"));
    info_label_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    apply_tabular_figures(info_label_);
    info_label_->hide();
    root->addWidget(info_label_);

    presets_ = presets_for(task_name_);
    if (!presets_.empty()) {
        auto* row = new QFormLayout();
        preset_combo_ = new QComboBox(this);
        preset_combo_->setObjectName(QStringLiteral("task.preset"));
        preset_combo_->setToolTip(tr("Fill the parameters with a ready-made combination. "
                                     "Changing any parameter afterwards switches to Custom."));
        for (const Preset& preset : presets_) {
            preset_combo_->addItem(preset.name);
        }
        preset_combo_->addItem(custom_preset_name());
        row->addRow(tr("Preset"), preset_combo_);
        root->addLayout(row);
        connect(preset_combo_, qOverload<int>(&QComboBox::activated), this, [this](int index) {
            if (index >= 0 && index < static_cast<int>(presets_.size())) {
                select_preset(presets_[static_cast<std::size_t>(index)].name);
            }
        });
    }

    auto* general_form = new QFormLayout();
    general_form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
    auto* advanced_form = new QFormLayout();
    advanced_form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);

    bool any_advanced = false;
    for (std::size_t i = 0; i < fields_.size(); ++i) {
        const bool is_advanced = i >= kGeneralCount;
        any_advanced = any_advanced || is_advanced;
        add_field(fields_[i].spec, is_advanced, is_advanced ? advanced_form : general_form);
    }

    if (any_advanced) {
        auto* general_box = new QGroupBox(tr("General"), this);
        general_box->setObjectName(QStringLiteral("group.general"));
        general_box->setLayout(general_form);
        root->addWidget(general_box);

        advanced_group_ = new QGroupBox(tr("Advanced"), this);
        advanced_group_->setObjectName(QStringLiteral("group.advanced"));
        advanced_group_->setCheckable(true);
        advanced_group_->setChecked(false);
        auto* content = new QWidget(advanced_group_);
        content->setObjectName(QStringLiteral("group.advanced.content"));
        content->setLayout(advanced_form);
        content->setVisible(false);
        auto* group_layout = new QVBoxLayout(advanced_group_);
        group_layout->addWidget(content);
        connect(advanced_group_, &QGroupBox::toggled, content, &QWidget::setVisible);
        root->addWidget(advanced_group_);
    } else {
        root->addLayout(general_form);
    }

    estimate_label_ = new QLabel(this);
    estimate_label_->setObjectName(QStringLiteral("task.estimate"));
    estimate_label_->setWordWrap(true);
    estimate_label_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    apply_tabular_figures(estimate_label_);
    estimate_label_->hide();
    root->addWidget(estimate_label_);

    ram_warning_label_ = new QLabel(this);
    ram_warning_label_->setObjectName(QStringLiteral("task.ram_warning"));
    ram_warning_label_->setWordWrap(true);
    apply_tabular_figures(ram_warning_label_);
    ram_warning_label_->hide();
    root->addWidget(ram_warning_label_);

    buttons_ = new QDialogButtonBox(
        QDialogButtonBox::Ok | QDialogButtonBox::Cancel | QDialogButtonBox::RestoreDefaults, this);
    buttons_->setObjectName(QStringLiteral("task.buttons"));
    buttons_->button(QDialogButtonBox::RestoreDefaults)->setText(tr("Reset to defaults"));
    buttons_->button(QDialogButtonBox::RestoreDefaults)->setObjectName(QStringLiteral("task.reset"));
    buttons_->button(QDialogButtonBox::Ok)->setObjectName(QStringLiteral("task.ok"));
    buttons_->button(QDialogButtonBox::Cancel)->setObjectName(QStringLiteral("task.cancel"));
    connect(buttons_, &QDialogButtonBox::accepted, this, &TaskDialog::accept);
    connect(buttons_, &QDialogButtonBox::rejected, this, &QDialog::reject);
    connect(buttons_->button(QDialogButtonBox::RestoreDefaults), &QPushButton::clicked, this,
            &TaskDialog::reset_to_defaults);
    root->addWidget(buttons_);
}

void TaskDialog::add_field(const ParamSpec& spec, bool is_advanced, QFormLayout* form) {
    Field* field = find(spec.name);
    const std::size_t index = static_cast<std::size_t>(field - fields_.data());
    field->advanced = is_advanced;
    const QString object = q(spec.name);
    const QString tip = q(spec.doc);

    auto* host = new QWidget(this);
    auto* column = new QVBoxLayout(host);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(2);

    auto mark_dirty = [this, index]() {
        fields_[index].dirty = true;
        note_edit();
        refresh_estimate();
    };

    switch (field->kind) {
        case EditorKind::CheckBox: {
            auto* box = new QCheckBox(host);
            field->editor = box;
            connect(box, &QCheckBox::toggled, this, mark_dirty);
            column->addWidget(box);
            break;
        }
        case EditorKind::SpinBox: {
            auto* spin = spec.power_of_two ? static_cast<QSpinBox*>(new PowerOfTwoSpinBox(host))
                                           : new QSpinBox(host);
            // The declared range wins. Without one, the old heuristic: a negative default
            // suggests the parameter takes negative values, so the floor is the default and
            // anything below 0 stays out of reach; a non-negative default means 0 is a
            // sensible floor.
            const std::int64_t default_value =
                std::holds_alternative<std::int64_t>(spec.default_value)
                    ? std::get<std::int64_t>(spec.default_value)
                    : 0;
            const int minimum =
                declared_bound(spec.minimum, static_cast<int>(std::min<std::int64_t>(
                                                 default_value, 0)));
            const int maximum = declared_bound(spec.maximum, INT_MAX);
            if (spec.power_of_two) {
                const std::pair<int, int> legal = power_of_two_range(minimum, maximum);
                spin->setRange(legal.first, legal.second);
            } else {
                spin->setRange(minimum, maximum);
            }
            field->editor = spin;
            connect(spin, qOverload<int>(&QSpinBox::valueChanged), this, mark_dirty);
            column->addWidget(spin);
            break;
        }
        case EditorKind::DoubleSpinBox: {
            auto* spin = new QDoubleSpinBox(host);
            spin->setDecimals(kFloatDecimals);
            const double declared_min =
                std::holds_alternative<double>(spec.minimum) ? std::get<double>(spec.minimum)
                                                             : -kFloatLimit;
            const double declared_max =
                std::holds_alternative<double>(spec.maximum) ? std::get<double>(spec.maximum)
                                                             : kFloatLimit;
            spin->setRange(declared_min, declared_max);
            const double d = std::holds_alternative<double>(spec.default_value)
                                 ? std::get<double>(spec.default_value)
                                 : 0.0;
            spin->setSingleStep(std::abs(d) >= 10.0 ? 1.0 : 0.1);
            field->editor = spin;
            connect(spin, qOverload<double>(&QDoubleSpinBox::valueChanged), this, mark_dirty);
            column->addWidget(spin);
            break;
        }
        case EditorKind::ComboBox: {
            auto* combo = new QComboBox(host);
            combo->addItems(accepted_values(spec));
            field->editor = combo;
            connect(combo, qOverload<int>(&QComboBox::currentIndexChanged), this, mark_dirty);
            column->addWidget(combo);
            break;
        }
        case EditorKind::LineEdit:
        case EditorKind::PathEdit:
        case EditorKind::ListEdit: {
            auto* edit = new QLineEdit(host);
            field->editor = edit;
            connect(edit, &QLineEdit::textChanged, this, mark_dirty);
            if (field->kind == EditorKind::ListEdit) {
                edit->setPlaceholderText(QStringLiteral("[\"item 1\", \"item 2\"]"));
            }
            const bool browse = field->kind == EditorKind::PathEdit || spec.name == "filenames";
            if (browse) {
                auto* row = new QHBoxLayout();
                row->setContentsMargins(0, 0, 0, 0);
                row->addWidget(edit, 1);
                auto* button = new QPushButton(tr("Browse..."), host);
                button->setObjectName(QStringLiteral("browse.") + object);
                row->addWidget(button);
                column->addLayout(row);
                const bool saving = task_name_.rfind("Export", 0) == 0;
                const bool many = field->kind == EditorKind::ListEdit;
                connect(button, &QPushButton::clicked, this, [this, index, edit, saving, many]() {
                    const QString title = display_name(fields_[index].spec.name);
                    if (many) {
                        const QStringList files = QFileDialog::getOpenFileNames(this, title);
                        if (!files.isEmpty()) {
                            std::vector<std::string> items;
                            for (const QString& file : files) {
                                items.push_back(file.toStdString());
                            }
                            edit->setText(q(list_text(items)));
                            fields_[index].dirty = true;
                        }
                        return;
                    }
                    const QString file = saving
                                             ? QFileDialog::getSaveFileName(
                                                   this, title, edit->text(),
                                                   fields_[index].path_filter)
                                             : QFileDialog::getOpenFileName(
                                                   this, title, edit->text(),
                                                   fields_[index].path_filter);
                    if (!file.isEmpty()) {
                        edit->setText(file);
                        fields_[index].dirty = true;
                    }
                });
            } else {
                column->addWidget(edit);
            }
            break;
        }
    }
    field->editor->setObjectName(QStringLiteral("param.") + object);
    field->editor->setToolTip(tip);

    field->error_label = new QLabel(host);
    field->error_label->setObjectName(QStringLiteral("error.") + object);
    field->error_label->setStyleSheet(QStringLiteral("color: #d64545;"));
    field->error_label->setWordWrap(true);
    field->error_label->setVisible(false);
    column->addWidget(field->error_label);

    QString label_text = display_name(spec.name);
    if (field->required) {
        label_text += QStringLiteral(" *");
    }
    auto* label = new QLabel(label_text, this);
    label->setObjectName(QStringLiteral("label.") + object);
    label->setToolTip(tip);
    label->setBuddy(field->editor);
    form->addRow(label, host);

    load(*field, schema_default(*field));
}

ParamValue TaskDialog::schema_default(const Field& field) const {
    if (!is_unset(field.spec.default_value)) {
        return field.spec.default_value;
    }
    switch (field.spec.type) {
        case ParamType::Bool:
            return false;
        case ParamType::Int:
            return std::int64_t{0};
        case ParamType::Float:
            return 0.0;
        case ParamType::String:
            return std::string{};
        case ParamType::StringList:
            return std::vector<std::string>{};
    }
    return {};
}

void TaskDialog::load(Field& field, const ParamValue& value) {
    const QSignalBlocker blocker(field.editor);
    switch (field.kind) {
        case EditorKind::CheckBox:
            static_cast<QCheckBox*>(field.editor)->setChecked(std::get<bool>(value));
            break;
        case EditorKind::SpinBox: {
            auto* spin = static_cast<QSpinBox*>(field.editor);
            const std::int64_t v = std::get<std::int64_t>(value);
            spin->setValue(static_cast<int>(std::clamp<std::int64_t>(v, spin->minimum(), spin->maximum())));
            break;
        }
        case EditorKind::DoubleSpinBox:
            static_cast<QDoubleSpinBox*>(field.editor)->setValue(std::get<double>(value));
            break;
        case EditorKind::ComboBox: {
            auto* combo = static_cast<QComboBox*>(field.editor);
            const int at = combo->findText(q(std::get<std::string>(value)));
            combo->setCurrentIndex(std::max(at, 0));
            break;
        }
        case EditorKind::LineEdit:
        case EditorKind::PathEdit:
            static_cast<QLineEdit*>(field.editor)->setText(q(std::get<std::string>(value)));
            break;
        case EditorKind::ListEdit:
            static_cast<QLineEdit*>(field.editor)
                ->setText(q(list_text(std::get<std::vector<std::string>>(value))));
            break;
    }
    field.loaded = value;
    field.dirty = false;
}

ParamValue TaskDialog::read(const Field& field) const {
    if (!field.dirty) {
        return field.loaded;  // untouched: the exact schema (or remembered) value
    }
    switch (field.kind) {
        case EditorKind::CheckBox:
            return static_cast<QCheckBox*>(field.editor)->isChecked();
        case EditorKind::SpinBox:
            return static_cast<std::int64_t>(static_cast<QSpinBox*>(field.editor)->value());
        case EditorKind::DoubleSpinBox:
            return static_cast<QDoubleSpinBox*>(field.editor)->value();
        case EditorKind::ComboBox:
            return static_cast<QComboBox*>(field.editor)->currentText().toStdString();
        case EditorKind::LineEdit:
        case EditorKind::PathEdit:
            return static_cast<QLineEdit*>(field.editor)->text().toStdString();
        case EditorKind::ListEdit: {
            const std::string text = static_cast<QLineEdit*>(field.editor)->text().trimmed().toStdString();
            if (text.empty()) {
                return std::vector<std::string>{};
            }
            return parse_param_value(ParamType::StringList, text);
        }
    }
    return field.loaded;
}

void TaskDialog::set_error(Field& field, const QString& text) {
    const bool changed = field.error != text;
    field.error = text;
    field.error_label->setText(text);
    field.error_label->setVisible(!text.isEmpty());
    field.editor->setProperty("invalid", !text.isEmpty());
    field.editor->setToolTip(text.isEmpty() ? q(field.spec.doc) : text);
    if (changed) {
        // The "invalid" flag is a dynamic property the style sheet matches on; a property
        // change alone does not make Qt repaint the widget, so the style has to be
        // re-resolved. Only on a real transition: validate() runs on every OK.
        field.editor->style()->unpolish(field.editor);
        field.editor->style()->polish(field.editor);
        field.editor->update();
    }
}

/// The schema's own constraints, the ones an editor can also express. A spin box already
/// clamps to the declared range and a combo box can only hold a declared choice, so what is
/// left to catch here is a value that got in another way: a remembered setting, a typed
/// number, or a hand-set value in a test or a script.
QString TaskDialog::constraint_problem(const Field& field) const {
    const ParamSpec& spec = field.spec;
    const ParamValue value = read(field);
    if (const auto* integer = std::get_if<std::int64_t>(&value)) {
        if (const auto* low = std::get_if<std::int64_t>(&spec.minimum)) {
            if (*integer < *low) {
                return tr("Must be at least %1.").arg(*low);
            }
        }
        if (const auto* high = std::get_if<std::int64_t>(&spec.maximum)) {
            if (*integer > *high) {
                return tr("Must be at most %1.").arg(*high);
            }
        }
        if (spec.power_of_two && (*integer <= 0 || (*integer & (*integer - 1)) != 0)) {
            return tr("Must be a power of two.");
        }
    } else if (const auto* real = std::get_if<double>(&value)) {
        if (const auto* low = std::get_if<double>(&spec.minimum)) {
            if (*real < *low) {
                return tr("Must be at least %1.").arg(*low);
            }
        }
        if (const auto* high = std::get_if<double>(&spec.maximum)) {
            if (*real > *high) {
                return tr("Must be at most %1.").arg(*high);
            }
        }
    } else if (const auto* text = std::get_if<std::string>(&value)) {
        // Only a declared closed set is checked: the doc-scraped list is a display heuristic
        // and must not turn a free-text parameter into a rejected one.
        if (!spec.choices.empty() &&
            std::find(spec.choices.begin(), spec.choices.end(), *text) == spec.choices.end()) {
            return tr("Must be one of: %1.")
                .arg(accepted_values(spec).join(QStringLiteral(", ")));
        }
    }
    return {};
}

bool TaskDialog::validate() {
    bool ok = true;
    for (Field& field : fields_) {
        QString problem;
        try {
            const ParamValue value = read(field);
            problem = constraint_problem(field);
            if (problem.isEmpty() && field.required) {
                if (const auto* s = std::get_if<std::string>(&value)) {
                    if (QString::fromStdString(*s).trimmed().isEmpty()) {
                        problem = tr("This value is required.");
                    }
                } else if (const auto* list = std::get_if<std::vector<std::string>>(&value)) {
                    if (list->empty()) {
                        problem = tr("This value is required.");
                    }
                }
            }
        } catch (const std::exception& failure) {
            problem = tr("Not a valid list (%1). Use [\"a\", \"b\"].")
                          .arg(QString::fromUtf8(failure.what()));
        }
        set_error(field, problem);
        if (!problem.isEmpty()) {
            ok = false;
            if (field.advanced && advanced_group_ != nullptr) {
                advanced_group_->setChecked(true);
            }
        }
    }
    return ok;
}

QString TaskDialog::error(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr ? field->error : QString();
}

std::vector<std::string> TaskDialog::invalid_params() const {
    std::vector<std::string> names;
    for (const Field& field : fields_) {
        if (!field.error.isEmpty()) {
            names.push_back(field.spec.name);
        }
    }
    return names;
}

Params TaskDialog::params() const {
    Params result;
    for (const Field& field : fields_) {
        result.declare(field.spec);
    }
    for (const Field& field : fields_) {
        // A parameter with no default that was never set stays unset, so the
        // task sees "not provided" rather than an empty value it would have to
        // reject. A set or edited one is read as usual.
        if (!field.dirty && !field.touched &&
            std::holds_alternative<std::monostate>(field.spec.default_value)) {
            continue;
        }
        result.set(field.spec.name, read(field));
    }
    return result;
}

void TaskDialog::reset_to_defaults() {
    for (Field& field : fields_) {
        load(field, schema_default(field));
        set_error(field, QString());
    }
    sync_preset();
    refresh_estimate();
}

void TaskDialog::set_value(const std::string& param, const ParamValue& value) {
    if (Field* field = find(param)) {
        load(*field, value);
        field->touched = true;
        sync_preset();
        refresh_estimate();
    }
}

std::vector<TaskDialog::Preset> TaskDialog::presets_for(const std::string& task_name) {
    const auto i = [](std::int64_t v) { return ParamValue(v); };
    const auto b = [](bool v) { return ParamValue(v); };
    if (task_name == "MatchPhotos") {
        return {
            {tr("Draft"),
             {{"keypoint_limit", i(10000)},
              {"generic_preselection", b(false)},
              {"reference_preselection", b(true)},
              {"guided_matching", b(false)}}},
            {tr("Standard"),
             {{"keypoint_limit", i(40000)},
              {"generic_preselection", b(true)},
              {"reference_preselection", b(true)},
              {"guided_matching", b(false)}}},
            {tr("High detail"),
             {{"keypoint_limit", i(40000)},
              {"generic_preselection", b(true)},
              {"reference_preselection", b(true)},
              {"guided_matching", b(true)}}},
        };
    }
    if (task_name == "BuildDepthMaps") {
        const auto s = [](const char* v) { return ParamValue(std::string(v)); };
        return {
            {tr("Preview"), {{"downscale", i(8)}, {"filter_mode", s("disabled")}}},
            {tr("Balanced"), {{"downscale", i(4)}, {"filter_mode", s("mild")}}},
            {tr("Dense"), {{"downscale", i(2)}, {"filter_mode", s("moderate")}}},
            {tr("Ultra"), {{"downscale", i(1)}, {"filter_mode", s("aggressive")}}},
        };
    }
    return {};
}

QString TaskDialog::custom_preset_name() { return tr("Custom"); }

QString TaskDialog::current_preset() const {
    return preset_combo_ != nullptr ? preset_combo_->currentText() : QString();
}

bool TaskDialog::select_preset(const QString& name) {
    for (std::size_t p = 0; p < presets_.size(); ++p) {
        if (presets_[p].name != name) {
            continue;
        }
        for (const auto& [param, value] : presets_[p].values) {
            if (Field* field = find(param)) {
                load(*field, value);
                set_error(*field, QString());
            }
        }
        if (preset_combo_ != nullptr) {
            const QSignalBlocker blocker(preset_combo_);
            preset_combo_->setCurrentIndex(static_cast<int>(p));
        }
        refresh_estimate();
        return true;
    }
    return false;
}

void TaskDialog::note_edit() {
    if (preset_combo_ == nullptr) {
        return;
    }
    const QSignalBlocker blocker(preset_combo_);
    preset_combo_->setCurrentIndex(preset_combo_->count() - 1);
}

void TaskDialog::sync_preset() {
    if (preset_combo_ == nullptr) {
        return;
    }
    int chosen = preset_combo_->count() - 1;  // Custom
    for (std::size_t p = 0; p < presets_.size(); ++p) {
        bool all = true;
        for (const auto& [param, value] : presets_[p].values) {
            const Field* field = find(param);
            if (field == nullptr || format_param_value(read(*field)) != format_param_value(value)) {
                all = false;
                break;
            }
        }
        if (all) {
            chosen = static_cast<int>(p);
            break;
        }
    }
    const QSignalBlocker blocker(preset_combo_);
    preset_combo_->setCurrentIndex(chosen);
}

void TaskDialog::set_estimate_context(ChunkFacts facts, const ThroughputHistory* history) {
    estimate_facts_ = std::move(facts);
    estimate_history_ = history;
    refresh_estimate();
}

void TaskDialog::set_memory_budget(std::uint64_t bytes) {
    memory_budget_ = bytes;
    refresh_estimate();
}

void TaskDialog::refresh_estimate() {
    if (estimate_label_ == nullptr || ram_warning_label_ == nullptr) {
        return;
    }
    if (estimate_history_ == nullptr || registry_ == nullptr) {
        estimate_label_->hide();
        ram_warning_label_->hide();
        return;
    }
    const Estimate estimate =
        estimate_task(*registry_, task_name_, params(), estimate_facts_, *estimate_history_);
    const int sigma_percent =
        static_cast<int>(std::lround(estimate.seconds_sigma_rel * 100.0));
    estimate_label_->setText(
        tr("Estimated: ~%1 ± %2% · RAM ~%3 · disk ~%4 (%5)")
            .arg(format_estimate_duration(estimate.seconds))
            .arg(sigma_percent)
            .arg(QString::fromStdString(
                platform::format_gb(static_cast<double>(estimate.peak_ram_bytes))))
            .arg(QString::fromStdString(
                platform::format_gb(static_cast<double>(estimate.disk_bytes))))
            .arg(QString::fromStdString(estimate.basis)));
    estimate_label_->show();

    const std::uint64_t budget =
        memory_budget_ != 0 ? memory_budget_ : estimate_memory_budget();
    // Same camera rule as work_for, so the message never says "0-image block";
    // a chunk with no images to scale has no warning to give.
    const int images = static_cast<int>(std::lround(
        estimate_camera_count(task_name_, estimate_facts_)));
    if (images > 0 && needs_ram_warning(estimate, budget)) {
        ram_warning_label_->setText(
            tr("Same settings on an %1-image block would need ~%2 RAM")
                .arg(images)
                .arg(QString::fromStdString(
                    platform::format_gb(static_cast<double>(estimate.peak_ram_bytes)))));
        ram_warning_label_->show();
    } else {
        ram_warning_label_->clear();
        ram_warning_label_->hide();
    }
}

void TaskDialog::set_path_filter(const std::string& param, const QString& filter) {
    if (Field* field = find(param)) {
        field->path_filter = filter;
    }
}

QString TaskDialog::path_filter(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr ? field->path_filter : QString();
}

QWidget* TaskDialog::editor(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr ? field->editor : nullptr;
}

TaskDialog::EditorKind TaskDialog::kind(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr ? field->kind : EditorKind::LineEdit;
}

bool TaskDialog::required(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr && field->required;
}

bool TaskDialog::advanced(const std::string& param) const {
    const Field* field = find(param);
    return field != nullptr && field->advanced;
}

void TaskDialog::load_remembered() {
    for (Field& field : fields_) {
        if (is_unset(field.spec.default_value)) {
            continue;  // required values are never carried over
        }
        const QString key = settings_key(task_name_, field.spec.name);
        if (!settings_.contains(key)) {
            continue;
        }
        try {
            const ParamValue value =
                parse_param_value(field.spec.type, settings_.value(key).toString().toStdString());
            if (field.kind == EditorKind::ComboBox &&
                static_cast<QComboBox*>(field.editor)->findText(q(std::get<std::string>(value))) < 0) {
                continue;
            }
            load(field, value);
        } catch (const std::exception&) {
            // A stale or hand-edited entry: keep the schema default.
        }
    }
}

void TaskDialog::remember() const {
    for (const Field& field : fields_) {
        if (is_unset(field.spec.default_value)) {
            continue;
        }
        settings_.setValue(settings_key(task_name_, field.spec.name),
                           q(format_param_value(read(field))));
    }
}

void TaskDialog::accept() {
    if (!validate()) {
        return;
    }
    remember();
    QDialog::accept();
}

}  // namespace alphashape::gui
