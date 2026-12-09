#pragma once

/// @file xml_writer.hpp
/// @brief A tiny indenting XML text builder (elements, attributes, escaped
/// text). Header-only; used by the KML and tile-map writers.

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {

using XmlAttributes = std::vector<std::pair<std::string, std::string>>;

/// Escapes the five XML special characters.
inline std::string xml_escape(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default: out += c; break;
        }
    }
    return out;
}

/// Builds a document element by element. `open` / `close` nest, `element` writes
/// a leaf with text, `empty` a self-closing tag. Two-space indentation.
class XmlWriter {
public:
    explicit XmlWriter(bool declaration = true) {
        if (declaration) {
            out_ = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
        }
    }

    XmlWriter& open(const std::string& name, const XmlAttributes& attributes = {}) {
        indent();
        out_ += "<" + name + attribute_text(attributes) + ">\n";
        stack_.push_back(name);
        return *this;
    }

    XmlWriter& close() {
        if (stack_.empty()) {
            throw Error("XmlWriter: close() without a matching open()");
        }
        const std::string name = stack_.back();
        stack_.pop_back();
        indent();
        out_ += "</" + name + ">\n";
        return *this;
    }

    XmlWriter& element(const std::string& name, const std::string& text,
                       const XmlAttributes& attributes = {}) {
        indent();
        out_ += "<" + name + attribute_text(attributes) + ">" + xml_escape(text) + "</" + name +
                ">\n";
        return *this;
    }

    XmlWriter& empty(const std::string& name, const XmlAttributes& attributes = {}) {
        indent();
        out_ += "<" + name + attribute_text(attributes) + "/>\n";
        return *this;
    }

    /// The document text; every element must have been closed.
    std::string str() const {
        if (!stack_.empty()) {
            throw Error("XmlWriter: unclosed element <" + stack_.back() + ">");
        }
        return out_;
    }

private:
    static std::string attribute_text(const XmlAttributes& attributes) {
        std::string text;
        for (const auto& kv : attributes) {
            text += " " + kv.first + "=\"" + xml_escape(kv.second) + "\"";
        }
        return text;
    }
    void indent() { out_.append(stack_.size() * 2U, ' '); }

    std::string out_;
    std::vector<std::string> stack_;
};

}  // namespace alphashape
