#include "model/mesh/obj_reader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

const char* skip_space(const char* p) {
    while (*p != '\0' && is_space(*p)) {
        ++p;
    }
    return p;
}

std::string trim(const std::string& text) {
    std::size_t b = 0;
    std::size_t e = text.size();
    while (b < e && is_space(text[b])) {
        ++b;
    }
    while (e > b && is_space(text[e - 1])) {
        --e;
    }
    return text.substr(b, e - b);
}

std::string directory_of(const std::string& path) {
    const std::size_t slash = path.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

bool is_absolute_path(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    if (path[0] == '/' || path[0] == '\\') {
        return true;
    }
    return path.size() > 2 && path[1] == ':' && (path[2] == '/' || path[2] == '\\');
}

/// Parse one real number at `p`; advances past it. False when none is present.
bool parse_real(const char*& p, double& out) {
    p = skip_space(p);
    if (*p == '\0') {
        return false;
    }
    char* end = nullptr;
    out = std::strtod(p, &end);
    if (end == p || !std::isfinite(out)) {
        return false;
    }
    p = end;
    return true;
}

/// Parse an optionally signed integer at `p`, advancing. False when there is none.
bool parse_int(const char*& p, std::int64_t& out) {
    bool negative = false;
    const char* q = p;
    if (*q == '-' || *q == '+') {
        negative = *q == '-';
        ++q;
    }
    if (*q < '0' || *q > '9') {
        return false;
    }
    std::int64_t value = 0;
    while (*q >= '0' && *q <= '9') {
        value = value * 10 + (*q - '0');
        if (value > std::numeric_limits<std::int32_t>::max()) {
            return false;
        }
        ++q;
    }
    p = q;
    out = negative ? -value : value;
    return true;
}

/// Resolve a 1-based or negative OBJ index into a 0-based one; -1 when invalid.
std::int64_t resolve_index(std::int64_t raw, std::size_t count) {
    if (raw > 0 && static_cast<std::uint64_t>(raw) <= count) {
        return raw - 1;
    }
    if (raw < 0 && static_cast<std::uint64_t>(-raw) <= count) {
        return static_cast<std::int64_t>(count) + raw;
    }
    return -1;
}

bool is_freeform_keyword(const std::string& key) {
    static const std::set<std::string> kinds = {"curv", "curv2", "surf", "cstype", "deg",
                                                "bmat", "step",  "parm", "trim",   "hole",
                                                "scrv", "sp",    "end",  "con"};
    return kinds.count(key) != 0;
}

bool looks_numeric(const std::string& token) {
    char* end = nullptr;
    (void)std::strtod(token.c_str(), &end);
    return end != token.c_str() && *end == '\0';
}

/// The file name of a `map_Kd` statement: the tokens after the options (-s, -o,
/// ... and their numeric arguments).
std::string map_file_name(const std::string& statement) {
    std::istringstream tokens(statement);
    std::string token;
    std::string name;
    bool in_option = false;
    while (tokens >> token) {
        if (name.empty() && token[0] == '-' && !looks_numeric(token)) {
            in_option = true;
            continue;
        }
        if (name.empty() && in_option && looks_numeric(token)) {
            continue;
        }
        in_option = false;
        name += name.empty() ? token : " " + token;
    }
    return name;
}

/// The first `map_Kd` of one material library, restricted to the materials in
/// `wanted` when that set is non-empty; every map seen joins `distinct_maps`.
std::string first_diffuse_map(const std::string& mtl_path, const std::set<std::string>& wanted,
                              std::set<std::string>& distinct_maps) {
    std::ifstream in(mtl_path);
    if (!in) {
        return {};
    }
    std::string line;
    std::string material;
    std::string first;
    while (std::getline(in, line)) {
        const char* p = skip_space(line.c_str());
        if (std::strncmp(p, "newmtl", 6) == 0 && is_space(p[6])) {
            material = trim(p + 6);
        } else if (std::strncmp(p, "map_Kd", 6) == 0 && is_space(p[6])) {
            if (!wanted.empty() && wanted.count(material) == 0) {
                continue;
            }
            const std::string name = map_file_name(trim(p + 6));
            if (name.empty()) {
                continue;
            }
            distinct_maps.insert(name);
            if (first.empty()) {
                first = name;
            }
        }
    }
    return first;
}

}  // namespace

ObjContents read_obj(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw ProjectIOError("read_obj: cannot open '" + path + "' for reading");
    }

    ObjContents result;
    Mesh& mesh = result.mesh;
    std::size_t line_no = 0;
    auto fail = [&](const std::string& what) {
        throw ValueError("read_obj: " + path + ":" + std::to_string(line_no) + ": " + what);
    };

    std::size_t coloured_vertices = 0;
    bool any_textured_face = false;
    bool any_plain_face = false;
    std::vector<std::string> libraries;
    std::set<std::string> used_materials;

    std::string line;
    std::string continuation;
    std::vector<std::int64_t> corner_v;
    std::vector<std::int64_t> corner_t;

    while (std::getline(in, line)) {
        ++line_no;
        // Backslash continuation: join the following physical lines.
        for (;;) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (line.empty() || line.back() != '\\') {
                break;
            }
            line.pop_back();
            if (!std::getline(in, continuation)) {
                break;
            }
            ++line_no;
            line += ' ';
            line += continuation;
        }

        const char* p = skip_space(line.c_str());
        if (*p == '\0' || *p == '#') {
            continue;
        }
        const char c0 = p[0];
        const char c1 = p[1];

        if (c0 == 'v' && is_space(c1)) {
            double x = 0.0;
            double y = 0.0;
            double z = 0.0;
            p += 1;
            if (!parse_real(p, x) || !parse_real(p, y) || !parse_real(p, z)) {
                fail("malformed vertex position");
            }
            mesh.vertices.emplace_back(x, y, z);
            double r = 0.0;
            double g = 0.0;
            double b = 0.0;
            const char* q = p;
            if (parse_real(q, r) && parse_real(q, g) && parse_real(q, b)) {
                auto to_byte = [](double v) {
                    const double s = std::min(1.0, std::max(0.0, v)) * 255.0;
                    return static_cast<std::uint8_t>(std::lround(s));
                };
                // Colours count only when they start at the first vertex and never
                // skip one; a gap voids the whole attribute below.
                if (coloured_vertices + 1 == mesh.vertices.size()) {
                    mesh.colours.push_back(to_byte(r));
                    mesh.colours.push_back(to_byte(g));
                    mesh.colours.push_back(to_byte(b));
                    ++coloured_vertices;
                }
            }
        } else if (c0 == 'v' && c1 == 't' && is_space(p[2])) {
            double u = 0.0;
            double v = 0.0;
            p += 2;
            if (!parse_real(p, u)) {
                fail("malformed texture coordinate");
            }
            if (!parse_real(p, v)) {
                v = 0.0;
            }
            mesh.uvs.emplace_back(static_cast<float>(u), static_cast<float>(1.0 - v));
        } else if (c0 == 'v' && c1 == 'n' && is_space(p[2])) {
            continue;
        } else if (c0 == 'f' && is_space(c1)) {
            p += 1;
            corner_v.clear();
            corner_t.clear();
            bool has_t = false;
            bool plain = false;
            for (;;) {
                p = skip_space(p);
                if (*p == '\0') {
                    break;
                }
                std::int64_t vi = 0;
                if (!parse_int(p, vi)) {
                    fail("malformed face index");
                }
                const std::int64_t v0 = resolve_index(vi, mesh.vertices.size());
                if (v0 < 0) {
                    fail("face vertex index " + std::to_string(vi) + " is out of range");
                }
                std::int64_t t0 = -1;
                if (*p == '/') {
                    ++p;
                    if (*p != '/' && !is_space(*p) && *p != '\0') {
                        std::int64_t ti = 0;
                        if (!parse_int(p, ti)) {
                            fail("malformed texture index in a face");
                        }
                        t0 = resolve_index(ti, mesh.uvs.size());
                        if (t0 < 0) {
                            fail("face texture index " + std::to_string(ti) + " is out of range");
                        }
                    }
                    if (*p == '/') {
                        ++p;
                        std::int64_t ni = 0;
                        if (!parse_int(p, ni) || ni == 0) {
                            fail("malformed normal index in a face");
                        }
                    }
                }
                if (!is_space(*p) && *p != '\0') {
                    fail("unexpected character in a face corner");
                }
                if (t0 >= 0) {
                    has_t = true;
                } else {
                    plain = true;
                }
                corner_v.push_back(v0);
                corner_t.push_back(t0);
            }
            if (corner_v.size() < 3) {
                fail("a face needs at least three corners");
            }
            if (has_t && plain) {
                fail("a face mixes corners with and without texture coordinates");
            }
            if (has_t) {
                any_textured_face = true;
            } else {
                any_plain_face = true;
            }
            if (any_textured_face && any_plain_face) {
                fail("faces with and without texture coordinates in one file are not supported");
            }
            for (std::size_t k = 1; k + 1 < corner_v.size(); ++k) {
                mesh.faces.emplace_back(static_cast<int>(corner_v[0]),
                                        static_cast<int>(corner_v[k]),
                                        static_cast<int>(corner_v[k + 1]));
                if (has_t) {
                    mesh.uv_faces.emplace_back(static_cast<int>(corner_t[0]),
                                               static_cast<int>(corner_t[k]),
                                               static_cast<int>(corner_t[k + 1]));
                }
            }
        } else {
            const char* q = p;
            while (*q != '\0' && !is_space(*q)) {
                ++q;
            }
            const std::string key(p, static_cast<std::size_t>(q - p));
            if (key == "mtllib") {
                const std::string rest = trim(q);
                if (!rest.empty()) {
                    libraries.push_back(rest);
                }
            } else if (key == "usemtl") {
                const std::string rest = trim(q);
                if (!rest.empty()) {
                    used_materials.insert(rest);
                }
            } else if (is_freeform_keyword(key)) {
                fail("unsupported OBJ feature '" + key + "' (free-form geometry)");
            }
            // o, g, s, l, p, mg, ... carry nothing the mesh keeps.
        }
    }

    if (coloured_vertices != mesh.vertices.size()) {
        mesh.colours.clear();
    }
    if (!any_textured_face) {
        mesh.uvs.clear();
        mesh.uv_faces.clear();
    }

    if (any_textured_face) {
        std::set<std::string> distinct;
        std::string chosen;
        const std::string base = directory_of(path);
        for (const std::string& lib : libraries) {
            const std::string mtl = is_absolute_path(lib) ? lib : base + lib;
            const std::string name = first_diffuse_map(mtl, used_materials, distinct);
            if (chosen.empty()) {
                chosen = name;
            }
        }
        if (distinct.size() > 1) {
            throw ValueError("read_obj: " + path +
                             ": several different textures are used; only one texture per file "
                             "is supported");
        }
        if (!chosen.empty()) {
            result.texture_path = is_absolute_path(chosen) ? chosen : base + chosen;
        }
    }
    return result;
}

}  // namespace alphashape
