#pragma once

// Translations: choosing the language of the interface.
//
// Every user-visible string in the GUI goes through tr(), so a language is a QTranslator
// installed on the application before the windows are built. `Translations::install(locale)`
// looks for a compiled catalogue named `alphashape_<locale>.qm` (embedded under
// ":/alphashape/i18n", then in the `translations` folder beside the executable and in the
// ALPHASHAPE_TRANSLATIONS_DIR folder) and installs it; an empty locale follows the system.
//
// The pseudo-locale "qps-ploc" needs no catalogue: PseudoTranslator rewrites any source string
// into accented look-alikes inside square brackets, keeping format placeholders (%1, %n),
// keyboard accelerators ('&') and markup intact. A screen in that locale shows at a glance
// which strings were never wrapped in tr() (they stay plain), and the test uses it to prove
// that the mechanism reaches the widgets without a translation toolchain.

#include <QString>
#include <QStringList>
#include <QTranslator>

namespace alphashape::gui {

/// Name of the built-in pseudo-locale.
inline constexpr const char* kPseudoLocale = "qps-ploc";

/// Rewrites a source string the way PseudoTranslator does (exposed for tests).
QString pseudo_localize(const QString& source);

/// A translator that answers every lookup with pseudo_localize(source).
class PseudoTranslator : public QTranslator {
    Q_OBJECT

public:
    explicit PseudoTranslator(QObject* parent = nullptr) : QTranslator(parent) {}

    QString translate(const char* context, const char* source_text, const char* disambiguation,
                      int n) const override;
    bool isEmpty() const override { return false; }
};

class Translations {
public:
    /// Remove whatever translator an earlier install() put on the application, then install
    /// the one for `locale`. Returns true when a translator is now installed; false for the
    /// source language (empty or "en"), or when no catalogue was found for `locale` (the
    /// interface then stays in English).
    static bool install(const QString& locale);

    /// The locale last installed ("" for the source language).
    static QString current();

    /// Folders searched for `alphashape_<locale>.qm` after the embedded resources.
    static QStringList search_folders();

    /// Locales that have a catalogue (embedded or on disk) plus "en", sorted.
    static QStringList available_locales();

    /// The locale to use when the preference is empty: the system UI language, mapped to a
    /// catalogue that exists, else "" (source language).
    static QString system_locale();
};

}  // namespace alphashape::gui
