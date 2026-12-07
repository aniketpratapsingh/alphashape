#pragma once

// Mesh selection edits: crop to a selection, remove a selection, invert a
// selection and transform the vertices of a mesh.
//
// A selection is a flag vector with one byte per face (the default) or one byte
// per vertex (0 = not selected, nonzero = selected). A vertex selection is
// reduced to faces by a mode: "any" selects a face when at least one of its
// three vertices is selected, "all" when all three are. Every edit keeps the
// per-vertex attributes and the texture layout in lockstep with the faces that
// survive, so a cropped mesh stays textured.

#include <cstdint>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "model/mesh/mesh.hpp"

namespace alphashape {

enum class SelectionType { Face, Vertex };
enum class SelectionMode { Any, All };

/// Parse "face" / "vertex". Throws ValueError on anything else.
SelectionType parse_selection_type(const std::string& text);
/// Parse "any" / "all". Throws ValueError on anything else.
SelectionMode parse_selection_mode(const std::string& text);

/// One flag (0 or 1) per face for `selected` interpreted as `type` / `mode`.
/// `mode` only matters for a vertex selection. Throws ValueError when the length
/// of `selected` does not match the face (or vertex) count.
std::vector<std::uint8_t> selected_faces(const Mesh& mesh,
                                         const std::vector<std::uint8_t>& selected,
                                         SelectionType type, SelectionMode mode);

/// The complement of a selection: every flag flipped (0 -> 1, nonzero -> 0).
std::vector<std::uint8_t> invert_selection(const std::vector<std::uint8_t>& selected);

/// Drop every face whose flag in `face_flags` is nonzero, then drop the vertices
/// and texture coordinates nothing references any more. `face_flags` must hold
/// one entry per face.
void remove_faces(Mesh& mesh, const std::vector<std::uint8_t>& face_flags);

/// Keep only the faces whose flag in `face_flags` is nonzero (the complement of
/// remove_faces).
void keep_faces(Mesh& mesh, const std::vector<std::uint8_t>& face_flags);

/// Apply a 4x4 affine matrix to every vertex. Throws ValueError for a matrix that
/// is not finite, whose last row is not (0, 0, 0, 1), or whose linear part is
/// singular. A matrix with a negative determinant mirrors the surface, so the
/// triangle winding (and the matching uv_faces corners) is reversed to keep the
/// faces counter-clockwise seen from outside.
void transform_vertices(Mesh& mesh, const Eigen::Matrix4d& matrix);

}  // namespace alphashape
