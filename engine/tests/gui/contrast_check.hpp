#pragma once

// WCAG 2.1 contrast arithmetic and token lookup for the accessibility tests. Header-only: the
// only consumer is test_accessibility.cpp, but the formula is kept apart from the assertions so
// it can be checked against the published reference values on its own.

#include <algorithm>
#include <cmath>

#include <QColor>
#include <QJsonObject>
#include <QJsonValue>
#include <QString>
#include <QStringList>

namespace alphashape::gui::testing {

/// Relative luminance of an sRGB colour (WCAG 2.1, "relative luminance" definition).
inline double relative_luminance(const QColor& color) {
    const auto linear = [](double channel) {
        return channel <= 0.03928 ? channel / 12.92 : std::pow((channel + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * linear(static_cast<double>(color.redF())) +
           0.7152 * linear(static_cast<double>(color.greenF())) +
           0.0722 * linear(static_cast<double>(color.blueF()));
}

/// Contrast ratio between two colours, 1.0 .. 21.0, order-independent.
inline double contrast_ratio(const QColor& a, const QColor& b) {
    const double la = relative_luminance(a);
    const double lb = relative_luminance(b);
    return (std::max(la, lb) + 0.05) / (std::min(la, lb) + 0.05);
}

/// Normal text must reach 4.5:1; large text (>= 18 pt, or 14 pt bold) only 3:1. Every pair the
/// style sheets use is body-size text, so the tests hold all of them to the first bound.
constexpr double kNormalTextMinimum = 4.5;
constexpr double kLargeTextMinimum = 3.0;

/// Resolve a dotted path ("text.primary") under `root` to a colour; an invalid QColor when the
/// path does not lead to a string.
inline QColor resolve_token(const QJsonObject& root, const QString& path) {
    QJsonValue node = root;
    const QStringList parts = path.split(QLatin1Char('.'));
    for (const QString& part : parts) {
        node = node.toObject().value(part);
    }
    return node.isString() ? QColor(node.toString()) : QColor();
}

}  // namespace alphashape::gui::testing
