#include "model/mesh/ply_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "base/utils/error.hpp"

namespace alphashape {
namespace {

enum class Scalar { Int8, UInt8, Int16, UInt16, Int32, UInt32, Float32, Float64 };

struct Property {
    std::string name;
    Scalar type = Scalar::Float32;
    bool is_list = false;
    Scalar count_type = Scalar::UInt8;
};

struct Element {
    std::string name;
    std::size_t count = 0;
    std::vector<Property> properties;
};

bool parse_scalar(const std::string& text, Scalar& out) {
    if (text == "char" || text == "int8") {
        out = Scalar::Int8;
    } else if (text == "uchar" || text == "uint8") {
        out = Scalar::UInt8;
    } else if (text == "short" || text == "int16") {
        out = Scalar::Int16;
    } else if (text == "ushort" || text == "uint16") {
        out = Scalar::UInt16;
    } else if (text == "int" || text == "int32") {
        out = Scalar::Int32;
    } else if (text == "uint" || text == "uint32") {
        out = Scalar::UInt32;
    } else if (text == "float" || text == "float32") {
        out = Scalar::Float32;
    } else if (text == "double" || text == "float64") {
        out = Scalar::Float64;
    } else {
        return false;
    }
    return true;
}

std::size_t scalar_size(Scalar type) {
    switch (type) {
        case Scalar::Int8:
        case Scalar::UInt8:
            return 1;
        case Scalar::Int16:
        case Scalar::UInt16:
            return 2;
        case Scalar::Int32:
        case Scalar::UInt32:
        case Scalar::Float32:
            return 4;
        case Scalar::Float64:
            return 8;
    }
    return 4;
}

/// Decode one little-endian scalar from `bytes` (which holds scalar_size bytes).
double decode(Scalar type, const std::uint8_t* bytes) {
    switch (type) {
        case Scalar::Int8:
            return static_cast<double>(static_cast<std::int8_t>(bytes[0]));
        case Scalar::UInt8:
            return static_cast<double>(bytes[0]);
        case Scalar::Int16:
            return static_cast<double>(static_cast<std::int16_t>(
                static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8))));
        case Scalar::UInt16:
            return static_cast<double>(static_cast<std::uint16_t>(bytes[0] | (bytes[1] << 8)));
        case Scalar::Int32:
        case Scalar::UInt32: {
            const std::uint32_t u = static_cast<std::uint32_t>(bytes[0]) |
                                    (static_cast<std::uint32_t>(bytes[1]) << 8) |
                                    (static_cast<std::uint32_t>(bytes[2]) << 16) |
                                    (static_cast<std::uint32_t>(bytes[3]) << 24);
            return type == Scalar::Int32 ? static_cast<double>(static_cast<std::int32_t>(u))
                                         : static_cast<double>(u);
        }
        case Scalar::Float32: {
            const std::uint32_t u = static_cast<std::uint32_t>(bytes[0]) |
                                    (static_cast<std::uint32_t>(bytes[1]) << 8) |
                                    (static_cast<std::uint32_t>(bytes[2]) << 16) |
                                    (static_cast<std::uint32_t>(bytes[3]) << 24);
            float f = 0.0F;
            std::memcpy(&f, &u, sizeof f);
            return static_cast<double>(f);
        }
        case Scalar::Float64: {
            std::uint64_t u = 0;
            for (int i = 7; i >= 0; --i) {
                u = (u << 8) | bytes[i];
            }
            double d = 0.0;
            std::memcpy(&d, &u, sizeof d);
            return d;
        }
    }
    return 0.0;
}

/// Sequential value source over an open file, either text tokens or binary
/// scalars, behind one interface so the element loop is written once.
class Source {
public:
    Source(std::ifstream& file, bool binary, std::string path)
        : file_(file), binary_(binary), path_(std::move(path)) {
        if (binary_) {
            buffer_.resize(1U << 20);
        }
    }

    double next(Scalar type) {
        if (binary_) {
            std::uint8_t bytes[8];
            fetch(bytes, scalar_size(type));
            return decode(type, bytes);
        }
        return next_text();
    }

    void skip(Scalar type, std::size_t count) {
        if (binary_) {
            std::uint8_t bytes[8];
            for (std::size_t i = 0; i < count; ++i) {
                fetch(bytes, scalar_size(type));
            }
        } else {
            for (std::size_t i = 0; i < count; ++i) {
                (void)next_text();
            }
        }
    }

private:
    void fetch(std::uint8_t* out, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            if (pos_ == end_) {
                file_.read(reinterpret_cast<char*>(buffer_.data()),
                           static_cast<std::streamsize>(buffer_.size()));
                end_ = static_cast<std::size_t>(file_.gcount());
                pos_ = 0;
                if (end_ == 0) {
                    throw ProjectIOError("read_ply: '" + path_ + "' ends before the data does");
                }
            }
            out[i] = buffer_[pos_++];
        }
    }

    double next_text() {
        for (;;) {
            while (*cursor_ != '\0' && std::isspace(static_cast<unsigned char>(*cursor_)) != 0) {
                ++cursor_;
            }
            if (*cursor_ != '\0') {
                break;
            }
            if (!std::getline(file_, line_)) {
                throw ProjectIOError("read_ply: '" + path_ + "' ends before the data does");
            }
            cursor_ = line_.c_str();
        }
        char* end = nullptr;
        const double value = std::strtod(cursor_, &end);
        if (end == cursor_) {
            throw ValueError("read_ply: " + path_ + ": malformed number in the ASCII data");
        }
        cursor_ = end;
        return value;
    }

    std::ifstream& file_;
    bool binary_;
    std::string path_;
    std::vector<std::uint8_t> buffer_;
    std::size_t pos_ = 0;
    std::size_t end_ = 0;
    std::string line_;
    const char* cursor_ = "";
};

std::uint8_t to_byte(double value, bool unit_range) {
    const double scaled = unit_range ? value * 255.0 : value;
    return static_cast<std::uint8_t>(std::lround(std::min(255.0, std::max(0.0, scaled))));
}

}  // namespace

Mesh read_ply_mesh(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        throw ProjectIOError("read_ply: cannot open '" + path + "' for reading");
    }

    // -- header --------------------------------------------------------------
    std::string line;
    if (!std::getline(file, line) || line.compare(0, 3, "ply") != 0) {
        throw ValueError("read_ply: " + path + ": not a PLY file (missing 'ply' magic)");
    }
    bool binary = false;
    bool have_format = false;
    std::vector<Element> elements;
    bool header_done = false;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::istringstream words(line);
        std::string key;
        words >> key;
        if (key == "end_header") {
            header_done = true;
            break;
        }
        if (key == "format") {
            std::string kind;
            words >> kind;
            if (kind == "ascii") {
                binary = false;
            } else if (kind == "binary_little_endian") {
                binary = true;
            } else if (kind == "binary_big_endian") {
                throw ValueError("read_ply: " + path +
                                 ": big-endian PLY is not supported (use ascii or "
                                 "binary_little_endian)");
            } else {
                throw ValueError("read_ply: " + path + ": unknown PLY format '" + kind + "'");
            }
            have_format = true;
        } else if (key == "element") {
            Element element;
            long long count = -1;
            words >> element.name >> count;
            if (element.name.empty() || count < 0) {
                throw ValueError("read_ply: " + path + ": malformed element line");
            }
            element.count = static_cast<std::size_t>(count);
            elements.push_back(std::move(element));
        } else if (key == "property") {
            if (elements.empty()) {
                throw ValueError("read_ply: " + path + ": property before any element");
            }
            Property property;
            std::string first;
            words >> first;
            if (first == "list") {
                std::string count_type;
                std::string item_type;
                words >> count_type >> item_type >> property.name;
                property.is_list = true;
                if (!parse_scalar(count_type, property.count_type) ||
                    !parse_scalar(item_type, property.type)) {
                    throw ValueError("read_ply: " + path + ": unknown list type in '" + line + "'");
                }
            } else {
                words >> property.name;
                if (!parse_scalar(first, property.type)) {
                    throw ValueError("read_ply: " + path + ": unknown property type '" + first +
                                     "'");
                }
            }
            if (property.name.empty()) {
                throw ValueError("read_ply: " + path + ": malformed property line");
            }
            elements.back().properties.push_back(std::move(property));
        }
        // 'comment', 'obj_info' and blank lines are ignored.
    }
    if (!header_done || !have_format) {
        throw ValueError("read_ply: " + path + ": incomplete PLY header");
    }

    const Element* face_element = nullptr;
    for (const Element& element : elements) {
        if (element.name == "face") {
            face_element = &element;
        }
    }
    if (face_element == nullptr) {
        throw ValueError("read_ply: " + path + ": no 'face' element (a point cloud, not a mesh)");
    }

    // -- body ----------------------------------------------------------------
    Source source(file, binary, path);
    Mesh mesh;
    bool saw_vertex = false;

    for (const Element& element : elements) {
        if (element.name == "vertex") {
            saw_vertex = true;
            int ix = -1;
            int iy = -1;
            int iz = -1;
            int ir = -1;
            int ig = -1;
            int ib = -1;
            int ic = -1;
            for (std::size_t k = 0; k < element.properties.size(); ++k) {
                const Property& pr = element.properties[k];
                const int idx = static_cast<int>(k);
                if (pr.is_list) {
                    continue;
                }
                if (pr.name == "x") {
                    ix = idx;
                } else if (pr.name == "y") {
                    iy = idx;
                } else if (pr.name == "z") {
                    iz = idx;
                } else if (pr.name == "red") {
                    ir = idx;
                } else if (pr.name == "green") {
                    ig = idx;
                } else if (pr.name == "blue") {
                    ib = idx;
                } else if (pr.name == "confidence") {
                    ic = idx;
                }
            }
            if (ix < 0 || iy < 0 || iz < 0) {
                throw ValueError("read_ply: " + path + ": vertex element lacks x, y or z");
            }
            const bool colours = ir >= 0 && ig >= 0 && ib >= 0;
            const bool unit_colours =
                colours && (element.properties[static_cast<std::size_t>(ir)].type == Scalar::Float32 ||
                            element.properties[static_cast<std::size_t>(ir)].type == Scalar::Float64);
            mesh.vertices.reserve(element.count);
            if (colours) {
                mesh.colours.reserve(element.count * 3U);
            }
            if (ic >= 0) {
                mesh.confidence.reserve(element.count);
            }
            std::vector<double> values(element.properties.size(), 0.0);
            for (std::size_t i = 0; i < element.count; ++i) {
                for (std::size_t k = 0; k < element.properties.size(); ++k) {
                    const Property& pr = element.properties[k];
                    if (pr.is_list) {
                        const auto n = static_cast<std::size_t>(source.next(pr.count_type));
                        source.skip(pr.type, n);
                        values[k] = 0.0;
                    } else {
                        values[k] = source.next(pr.type);
                    }
                }
                mesh.vertices.emplace_back(values[static_cast<std::size_t>(ix)],
                                           values[static_cast<std::size_t>(iy)],
                                           values[static_cast<std::size_t>(iz)]);
                if (colours) {
                    mesh.colours.push_back(to_byte(values[static_cast<std::size_t>(ir)], unit_colours));
                    mesh.colours.push_back(to_byte(values[static_cast<std::size_t>(ig)], unit_colours));
                    mesh.colours.push_back(to_byte(values[static_cast<std::size_t>(ib)], unit_colours));
                }
                if (ic >= 0) {
                    mesh.confidence.push_back(
                        static_cast<float>(values[static_cast<std::size_t>(ic)]));
                }
            }
        } else if (&element == face_element) {
            int index_prop = -1;
            for (std::size_t k = 0; k < element.properties.size(); ++k) {
                const Property& pr = element.properties[k];
                if (pr.is_list && (pr.name == "vertex_indices" || pr.name == "vertex_index")) {
                    index_prop = static_cast<int>(k);
                }
            }
            if (index_prop < 0) {
                throw ValueError("read_ply: " + path +
                                 ": face element has no vertex_indices list");
            }
            if (!saw_vertex) {
                throw ValueError("read_ply: " + path + ": face element precedes the vertices");
            }
            mesh.faces.reserve(element.count);
            const double vertex_count = static_cast<double>(mesh.vertices.size());
            std::vector<int> corners;
            for (std::size_t i = 0; i < element.count; ++i) {
                for (std::size_t k = 0; k < element.properties.size(); ++k) {
                    const Property& pr = element.properties[k];
                    if (!pr.is_list) {
                        source.skip(pr.type, 1);
                        continue;
                    }
                    const auto n = static_cast<std::size_t>(source.next(pr.count_type));
                    if (static_cast<int>(k) != index_prop) {
                        source.skip(pr.type, n);
                        continue;
                    }
                    corners.clear();
                    for (std::size_t c = 0; c < n; ++c) {
                        const double v = source.next(pr.type);
                        if (v < 0.0 || v >= vertex_count) {
                            throw ValueError("read_ply: " + path + ": face " + std::to_string(i) +
                                             " references a vertex out of range");
                        }
                        corners.push_back(static_cast<int>(v));
                    }
                    if (corners.size() < 3) {
                        throw ValueError("read_ply: " + path + ": face " + std::to_string(i) +
                                         " has fewer than three corners");
                    }
                    for (std::size_t c = 1; c + 1 < corners.size(); ++c) {
                        mesh.faces.emplace_back(corners[0], corners[c], corners[c + 1]);
                    }
                }
            }
        } else {
            // Unknown element: consume and discard.
            for (std::size_t i = 0; i < element.count; ++i) {
                for (const Property& pr : element.properties) {
                    if (pr.is_list) {
                        const auto n = static_cast<std::size_t>(source.next(pr.count_type));
                        source.skip(pr.type, n);
                    } else {
                        source.skip(pr.type, 1);
                    }
                }
            }
        }
    }
    return mesh;
}

}  // namespace alphashape
