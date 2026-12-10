#include "common/algorithm/raster/raster_calculator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "base/utils/error.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace alphashape {

namespace {

enum class FunctionId { Min, Max, Abs, Sqrt, Log, Exp, Clamp, Ndvi };

struct FunctionSpec {
    const char* name;
    FunctionId id;
    int arity;
};

constexpr FunctionSpec kFunctions[] = {
    {"min", FunctionId::Min, 2},   {"max", FunctionId::Max, 2},
    {"abs", FunctionId::Abs, 1},   {"sqrt", FunctionId::Sqrt, 1},
    {"log", FunctionId::Log, 1},   {"exp", FunctionId::Exp, 1},
    {"clamp", FunctionId::Clamp, 3}, {"ndvi", FunctionId::Ndvi, 2},
};

const FunctionSpec* find_function(const std::string& name) {
    for (const FunctionSpec& spec : kFunctions) {
        if (name == spec.name) {
            return &spec;
        }
    }
    return nullptr;
}

/// A NaN that survives the arithmetic: any non-finite result becomes this, so
/// the caller has one sentinel to test.
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

double finite_or_nan(double v) { return std::isfinite(v) ? v : kNaN; }

}  // namespace

/// Recursive-descent parser over the source text. Every error carries the
/// 0-based character position where the problem was found.
struct RasterExpression::Parser {
    const std::string& text;
    std::size_t pos = 0;
    std::vector<Node>& nodes;
    int max_band = 0;

    Parser(const std::string& source, std::vector<Node>& out) : text(source), nodes(out) {}

    [[noreturn]] void fail(std::size_t at, const std::string& message) const {
        throw ValueError("RasterExpression: " + message + " at position " +
                         std::to_string(at));
    }

    void skip_space() {
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
            ++pos;
        }
    }

    bool at_end() {
        skip_space();
        return pos >= text.size();
    }

    char peek() {
        skip_space();
        return pos < text.size() ? text[pos] : '\0';
    }

    int add(Node node) {
        nodes.push_back(node);
        return static_cast<int>(nodes.size()) - 1;
    }

    int parse_expression() {
        int left = parse_term();
        for (;;) {
            const char c = peek();
            if (c != '+' && c != '-') {
                return left;
            }
            ++pos;
            const int right = parse_term();
            Node node;
            node.kind = c == '+' ? Node::Kind::Add : Node::Kind::Sub;
            node.a = left;
            node.b = right;
            left = add(node);
        }
    }

    int parse_term() {
        int left = parse_unary();
        for (;;) {
            const char c = peek();
            if (c != '*' && c != '/') {
                return left;
            }
            ++pos;
            const int right = parse_unary();
            Node node;
            node.kind = c == '*' ? Node::Kind::Mul : Node::Kind::Div;
            node.a = left;
            node.b = right;
            left = add(node);
        }
    }

    int parse_unary() {
        if (peek() == '-') {
            ++pos;
            const int operand = parse_unary();
            Node node;
            node.kind = Node::Kind::Negate;
            node.a = operand;
            return add(node);
        }
        if (peek() == '+') {
            ++pos;
            return parse_unary();
        }
        return parse_power();
    }

    int parse_power() {
        const int base = parse_primary();
        if (peek() == '^') {
            ++pos;
            // Right-associative, and the exponent may itself be unary-negated.
            const int exponent = parse_unary();
            Node node;
            node.kind = Node::Kind::Pow;
            node.a = base;
            node.b = exponent;
            return add(node);
        }
        return base;
    }

    int parse_primary() {
        skip_space();
        if (pos >= text.size()) {
            fail(pos, "unexpected end of expression");
        }
        const char c = text[pos];
        if (c == '(') {
            ++pos;
            const int inner = parse_expression();
            if (peek() != ')') {
                fail(pos, "expected ')'");
            }
            ++pos;
            return inner;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) != 0 || c == '.') {
            return parse_number();
        }
        if (std::isalpha(static_cast<unsigned char>(c)) != 0) {
            return parse_identifier();
        }
        fail(pos, std::string("unexpected character '") + c + "'");
    }

    int parse_number() {
        const std::size_t start = pos;
        bool seen_digit = false;
        while (pos < text.size() && std::isdigit(static_cast<unsigned char>(text[pos])) != 0) {
            ++pos;
            seen_digit = true;
        }
        if (pos < text.size() && text[pos] == '.') {
            ++pos;
            while (pos < text.size() &&
                   std::isdigit(static_cast<unsigned char>(text[pos])) != 0) {
                ++pos;
                seen_digit = true;
            }
        }
        if (!seen_digit) {
            fail(start, "malformed number");
        }
        if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
            const std::size_t exp_start = pos;
            ++pos;
            if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
                ++pos;
            }
            bool exp_digit = false;
            while (pos < text.size() &&
                   std::isdigit(static_cast<unsigned char>(text[pos])) != 0) {
                ++pos;
                exp_digit = true;
            }
            if (!exp_digit) {
                fail(exp_start, "malformed exponent");
            }
        }
        const std::string token = text.substr(start, pos - start);
        double value = 0.0;
        try {
            value = std::stod(token);
        } catch (const std::exception&) {
            fail(start, "malformed number '" + token + "'");
        }
        if (!std::isfinite(value)) {
            fail(start, "number '" + token + "' is out of range");
        }
        Node node;
        node.kind = Node::Kind::Number;
        node.value = value;
        return add(node);
    }

    int parse_identifier() {
        const std::size_t start = pos;
        while (pos < text.size() &&
               (std::isalnum(static_cast<unsigned char>(text[pos])) != 0 || text[pos] == '_')) {
            ++pos;
        }
        const std::string name = text.substr(start, pos - start);
        // A band reference: B followed by one digit 1..8.
        if (name.size() == 2 && (name[0] == 'B' || name[0] == 'b') &&
            name[1] >= '1' && name[1] <= '8') {
            const int band = name[1] - '1';
            max_band = std::max(max_band, band + 1);
            Node node;
            node.kind = Node::Kind::Band;
            node.band = band;
            return add(node);
        }
        if (name.size() == 2 && (name[0] == 'B' || name[0] == 'b') &&
            std::isdigit(static_cast<unsigned char>(name[1])) != 0) {
            fail(start, "band reference '" + name + "' is outside B1..B8");
        }
        const FunctionSpec* spec = find_function(name);
        if (spec == nullptr) {
            fail(start, "unknown function or band '" + name + "'");
        }
        if (peek() != '(') {
            fail(pos, "expected '(' after '" + name + "'");
        }
        ++pos;
        std::vector<int> args;
        if (peek() != ')') {
            for (;;) {
                args.push_back(parse_expression());
                if (peek() == ',') {
                    ++pos;
                    continue;
                }
                break;
            }
        }
        if (peek() != ')') {
            fail(pos, "expected ')'");
        }
        ++pos;
        if (args.empty()) {
            fail(start, "'" + name + "' needs at least one argument");
        }
        if (static_cast<int>(args.size()) != spec->arity) {
            fail(start, "'" + name + "' takes " + std::to_string(spec->arity) +
                            " argument(s), got " + std::to_string(args.size()));
        }
        Node node;
        node.kind = Node::Kind::Function;
        node.function = static_cast<int>(spec->id);
        node.a = args[0];
        if (args.size() > 1) {
            node.b = args[1];
        }
        if (args.size() > 2) {
            node.c = args[2];
        }
        return add(node);
    }
};

void RasterExpression::parse() {
    Parser parser(text_, nodes_);
    if (parser.at_end()) {
        throw ValueError("RasterExpression: empty expression");
    }
    root_ = parser.parse_expression();
    if (!parser.at_end()) {
        parser.fail(parser.pos, "unexpected trailing input");
    }
    max_band_ = parser.max_band;
}

RasterExpression::RasterExpression(const std::string& text) : text_(text) { parse(); }

namespace {

/// Evaluates one node given its already-evaluated children.
double apply(const RasterExpression::Node& node, double a, double b, double c) {
    switch (node.kind) {
        case RasterExpression::Node::Kind::Number:
            return node.value;
        case RasterExpression::Node::Kind::Band:
            return a;  // the caller passes the band value in `a`
        case RasterExpression::Node::Kind::Negate:
            return -a;
        case RasterExpression::Node::Kind::Add:
            return finite_or_nan(a + b);
        case RasterExpression::Node::Kind::Sub:
            return finite_or_nan(a - b);
        case RasterExpression::Node::Kind::Mul:
            return finite_or_nan(a * b);
        case RasterExpression::Node::Kind::Div:
            return b == 0.0 ? kNaN : finite_or_nan(a / b);
        case RasterExpression::Node::Kind::Pow:
            return finite_or_nan(std::pow(a, b));
        case RasterExpression::Node::Kind::Function:
            break;
    }
    switch (static_cast<FunctionId>(node.function)) {
        case FunctionId::Min:
            return std::min(a, b);
        case FunctionId::Max:
            return std::max(a, b);
        case FunctionId::Abs:
            return std::fabs(a);
        case FunctionId::Sqrt:
            return a < 0.0 ? kNaN : std::sqrt(a);
        case FunctionId::Log:
            return a <= 0.0 ? kNaN : std::log(a);
        case FunctionId::Exp:
            return finite_or_nan(std::exp(a));
        case FunctionId::Clamp:
            return std::clamp(a, b, c);
        case FunctionId::Ndvi: {
            const double sum = a + b;
            return sum == 0.0 ? kNaN : finite_or_nan((a - b) / sum);
        }
    }
    return kNaN;
}

}  // namespace

double RasterExpression::evaluate_into(const std::vector<const GeoRaster<float>*>& bands,
                                       int col, int row, std::vector<double>& stack) const {
    // A post-order walk: children precede parents in `nodes_`, so a forward
    // scan with a value stack is enough.
    stack.clear();
    for (const Node& node : nodes_) {
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        if (node.kind == Node::Kind::Band) {
            const std::size_t index = static_cast<std::size_t>(node.band);
            a = index < bands.size() && bands[index] != nullptr
                    ? static_cast<double>(bands[index]->at(col, row))
                    : kNaN;
        } else {
            if (node.c >= 0) {
                c = stack[static_cast<std::size_t>(node.c)];
            }
            if (node.b >= 0) {
                b = stack[static_cast<std::size_t>(node.b)];
            }
            if (node.a >= 0) {
                a = stack[static_cast<std::size_t>(node.a)];
            }
        }
        stack.push_back(apply(node, a, b, c));
    }
    return root_ >= 0 ? stack[static_cast<std::size_t>(root_)] : kNaN;
}

double RasterExpression::evaluate(const std::vector<const GeoRaster<float>*>& bands, int col,
                                  int row) const {
    std::vector<double> stack;
    stack.reserve(nodes_.size());
    return evaluate_into(bands, col, row, stack);
}

GeoRaster<float> RasterExpression::evaluate(const std::vector<const GeoRaster<float>*>& bands,
                                            const RasterGrid& grid) const {
    GeoRaster<float> out;
    out.grid = grid;
    out.channels = 1;
    const std::size_t cells =
        static_cast<std::size_t>(grid.width) * static_cast<std::size_t>(grid.height);
    out.data.assign(cells, std::numeric_limits<float>::quiet_NaN());
    if (grid.width <= 0 || grid.height <= 0) {
        return out;
    }
    const int width = grid.width;
    const int height = grid.height;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int row = 0; row < height; ++row) {
        std::vector<double> stack;
        stack.reserve(nodes_.size());
        for (int col = 0; col < width; ++col) {
            const double value = evaluate_into(bands, col, row, stack);
            out.data[static_cast<std::size_t>(row) * static_cast<std::size_t>(width) +
                     static_cast<std::size_t>(col)] = static_cast<float>(value);
        }
    }
    return out;
}

GeoRaster<float> evaluate_raster_expression(const std::string& expression,
                                            const std::vector<const GeoRaster<float>*>& bands,
                                            const RasterGrid& grid) {
    const RasterExpression parsed(expression);
    return parsed.evaluate(bands, grid);
}

}  // namespace alphashape
