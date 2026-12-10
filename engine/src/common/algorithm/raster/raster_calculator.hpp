#pragma once

// Raster calculator: a small expression language evaluated per cell over a set
// of float planes.
//
// GRAMMAR (usual mathematical precedence, tightest first)
//
//   expression := term (('+' | '-') term)*
//   term       := unary (('*' | '/') unary)*
//   unary      := '-' unary | power
//   power      := primary ('^' unary)?          // right-associative
//   primary    := number | band | function '(' args ')' | '(' expression ')'
//   band       := 'B' digit                     // B1..B8, 1-based
//   function   := min | max | abs | sqrt | log | exp | clamp | ndvi
//
// `^` binds tighter than unary minus, so -B1^2 is -(B1^2), and it is
// right-associative, so 2^3^2 is 2^(3^2). A function call takes the arity its
// name implies: min/max/ndvi take two arguments, clamp takes three, the rest
// one. Numbers may be integers, decimals or exponent form (1, 1.5, 2e-3).
//
// EVALUATION
//
// Every cell is evaluated in double precision and stored as float. A division
// by zero, a negative square root, a non-positive logarithm, or any other
// non-finite intermediate yields NaN, which the caller writes as nodata. The
// evaluator is vectorised over rows and parallelised across rows with OpenMP
// when the build has it; the result is independent of the thread count because
// each cell is computed from its own inputs only.

#include <cstddef>
#include <string>
#include <vector>

#include "model/raster/geo_raster.hpp"

namespace alphashape {

/// A parsed expression, ready to evaluate. Construction throws ValueError with
/// the 0-based character position of the first problem.
class RasterExpression {
public:
    /// One node of the expression tree. A flat vector with child indices keeps
    /// the tree trivially copyable and cache-friendly; the parser appends
    /// children before their parent, so a post-order walk is a forward scan.
    struct Node {
        enum class Kind { Number, Band, Negate, Add, Sub, Mul, Div, Pow, Function };
        Kind kind = Kind::Number;
        double value = 0.0;  ///< Number
        int band = 0;        ///< Band, 0-based
        int function = 0;    ///< Function id
        int a = -1;          ///< first child
        int b = -1;          ///< second child
        int c = -1;          ///< third child (clamp)
    };

    /// Parses `text`. Throws ValueError for a syntax error, an unknown
    /// function, a wrong argument count, or a band reference outside B1..B8.
    explicit RasterExpression(const std::string& text);

    /// The highest band index the expression references (0 when it uses none).
    int max_band() const { return max_band_; }

    /// Evaluates the expression at one cell. `bands` holds one plane per band,
    /// indexed from 0 (B1). A band the expression references but `bands` does
    /// not provide reads as NaN, so the cell becomes nodata rather than
    /// silently reading a wrong plane.
    double evaluate(const std::vector<const GeoRaster<float>*>& bands, int col, int row) const;

    /// Evaluates over every cell of `grid`, writing one float per cell. The
    /// planes in `bands` must all be on `grid`; a missing band yields NaN.
    GeoRaster<float> evaluate(const std::vector<const GeoRaster<float>*>& bands,
                              const RasterGrid& grid) const;

    /// The source text, for diagnostics.
    const std::string& text() const { return text_; }

private:
    struct Parser;
    void parse();
    /// Evaluates one cell into `stack` (scratch, resized as needed).
    double evaluate_into(const std::vector<const GeoRaster<float>*>& bands, int col, int row,
                         std::vector<double>& stack) const;

    std::string text_;
    std::vector<Node> nodes_;
    int root_ = -1;
    int max_band_ = 0;
};

/// Convenience: parse and evaluate in one call.
GeoRaster<float> evaluate_raster_expression(const std::string& expression,
                                            const std::vector<const GeoRaster<float>*>& bands,
                                            const RasterGrid& grid);

}  // namespace alphashape
