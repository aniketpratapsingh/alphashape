#include "apps/gui/translations.hpp"

#include <memory>

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QLocale>
#include <QStringList>

namespace alphashape::gui {

namespace {

QTranslator* g_installed = nullptr;
QString g_current;

/// A look-alike for an ASCII letter, or the letter itself when there is none.
QChar accent_of(QChar c) {
    static const char16_t kLower[] = u"åɓçðéƒĝĥîĵķļḿñöþǫŕšţüṽŵẋýž";
    static const char16_t kUpper[] = u"ÅƁÇÐÉƑĜĤÎĴĶĻḾÑÖÞǪŔŠŢÜṼŴẊÝŽ";
    if (c >= QLatin1Char('a') && c <= QLatin1Char('z')) {
        return QChar(kLower[c.unicode() - u'a']);
    }
    if (c >= QLatin1Char('A') && c <= QLatin1Char('Z')) {
        return QChar(kUpper[c.unicode() - u'A']);
    }
    return c;
}

QString catalogue_name(const QString& locale) {
    return QStringLiteral("alphashape_") + locale;
}

/// "de_DE" -> {"de_DE", "de"}: the most specific catalogue first.
QStringList locale_candidates(const QString& locale) {
    QStringList candidates{locale};
    const qsizetype cut = locale.indexOf(QLatin1Char('_'));
    if (cut > 0) {
        candidates << locale.left(cut);
    }
    return candidates;
}

std::unique_ptr<QTranslator> load_catalogue(const QString& locale) {
    for (const QString& candidate : locale_candidates(locale)) {
        auto translator = std::make_unique<QTranslator>();
        if (translator->load(catalogue_name(candidate),
                             QStringLiteral(":/alphashape/i18n"))) {
            return translator;
        }
        for (const QString& folder : Translations::search_folders()) {
            if (translator->load(catalogue_name(candidate), folder)) {
                return translator;
            }
        }
    }
    return nullptr;
}

}  // namespace

QString pseudo_localize(const QString& source) {
    if (source.isEmpty()) {
        return source;
    }
    QString out;
    out.reserve(source.size() + 2);
    out += QLatin1Char('[');
    bool in_tag = false;
    for (qsizetype i = 0; i < source.size(); ++i) {
        const QChar c = source.at(i);
        if (in_tag) {
            out += c;
            in_tag = c != QLatin1Char('>');
            continue;
        }
        if (c == QLatin1Char('<') && i + 1 < source.size() &&
            (source.at(i + 1).isLetter() || source.at(i + 1) == QLatin1Char('/'))) {
            in_tag = true;
            out += c;
            continue;
        }
        if (c == QLatin1Char('%') && i + 1 < source.size()) {
            // %1 ... %99, %n, %L1: copy the whole placeholder untouched.
            qsizetype end = i + 1;
            if (source.at(end) == QLatin1Char('L')) {
                ++end;
            }
            if (end < source.size() && source.at(end) == QLatin1Char('n')) {
                ++end;
            } else {
                const qsizetype limit = end + 2;
                while (end < source.size() && end < limit && source.at(end).isDigit()) {
                    ++end;
                }
            }
            out += source.mid(i, end - i);
            i = end - 1;
            continue;
        }
        out += accent_of(c);
    }
    out += QLatin1Char(']');
    return out;
}

QString PseudoTranslator::translate(const char*, const char* source_text, const char*,
                                    int) const {
    if (source_text == nullptr) {
        return {};
    }
    return pseudo_localize(QString::fromUtf8(source_text));
}

QStringList Translations::search_folders() {
    QStringList folders;
    const QString env = QString::fromLocal8Bit(qgetenv("ALPHASHAPE_TRANSLATIONS_DIR"));
    if (!env.isEmpty()) {
        folders << env;
    }
    if (QCoreApplication::instance() != nullptr) {
        const QString app_dir = QCoreApplication::applicationDirPath();
        folders << QDir(app_dir).filePath(QStringLiteral("translations"))
                << QDir(app_dir).filePath(QStringLiteral("../share/alphashape/translations"));
    }
    return folders;
}

QStringList Translations::available_locales() {
    QStringList found{QStringLiteral("en")};
    const QString prefix = catalogue_name(QString());
    QStringList folders = search_folders();
    folders.prepend(QStringLiteral(":/alphashape/i18n"));
    for (const QString& folder : folders) {
        const QDir dir(folder);
        const QStringList files = dir.entryList({prefix + QStringLiteral("*.qm")}, QDir::Files);
        for (const QString& file : files) {
            QString name = QFileInfo(file).completeBaseName();
            name.remove(0, prefix.size());
            if (!name.isEmpty() && !found.contains(name)) {
                found << name;
            }
        }
    }
    found.sort();
    return found;
}

QString Translations::system_locale() {
    const QStringList wanted = QLocale::system().uiLanguages();
    const QStringList have = available_locales();
    for (const QString& language : wanted) {
        const QString normal = QString(language).replace(QLatin1Char('-'), QLatin1Char('_'));
        for (const QString& candidate : locale_candidates(normal)) {
            if (candidate != QLatin1String("en") && have.contains(candidate)) {
                return candidate;
            }
        }
    }
    return {};
}

QString Translations::current() { return g_current; }

bool Translations::install(const QString& locale) {
    if (g_installed != nullptr) {
        QCoreApplication::removeTranslator(g_installed);
        delete g_installed;
        g_installed = nullptr;
    }
    g_current.clear();
    QString wanted = locale.trimmed();
    if (wanted.isEmpty()) {
        wanted = system_locale();
    }
    if (wanted.isEmpty() || wanted == QLatin1String("en")) {
        return false;
    }
    std::unique_ptr<QTranslator> translator;
    if (wanted == QLatin1String(kPseudoLocale)) {
        translator = std::make_unique<PseudoTranslator>();
    } else {
        translator = load_catalogue(wanted);
    }
    if (translator == nullptr) {
        return false;
    }
    g_installed = translator.release();
    QCoreApplication::installTranslator(g_installed);
    g_current = wanted;
    return true;
}

}  // namespace alphashape::gui
