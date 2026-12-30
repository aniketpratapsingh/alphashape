#include "model/crs/vertical.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <proj.h>

#include "base/utils/error.hpp"
#include "model/crs/proj_context.hpp"

namespace alphashape::crs {

namespace {

struct PjDeleter {
    void operator()(PJ* pj) const {
        if (pj != nullptr) {
            proj_destroy(pj);
        }
    }
};
using PjPtr = std::unique_ptr<PJ, PjDeleter>;

std::string proj_error(PJ_CONTEXT* ctx) {
    const int err = proj_context_errno(ctx);
    const char* text = err != 0 ? proj_context_errno_string(ctx, err) : nullptr;
    return text != nullptr && *text != '\0' ? std::string(text) : std::string("unknown PROJ error");
}

/// PROJ's own name for a vertical CRS's datum, used when a `VerticalCrs` has no
/// EPSG code: the names in `VerticalCrs::name` are PROJ/ISO names ("EGM96
/// height", "NAVD88 height"), which is exactly what proj.db's vertical_crs
/// table stores. The list is built once per process.
struct VerticalName {
    std::string name;
    int epsg = 0;
};

const std::vector<VerticalName>& vertical_names() {
    static const std::vector<VerticalName> names = [] {
        std::vector<VerticalName> out;
        PJ_CONTEXT* ctx = thread_context();
        PROJ_STRING_LIST codes =
            proj_get_codes_from_database(ctx, "EPSG", PJ_TYPE_VERTICAL_CRS, 0);
        if (codes == nullptr) {
            return out;
        }
        for (char** it = codes; *it != nullptr; ++it) {
            const int code = std::atoi(*it);
            if (code == 0) {
                continue;
            }
            PjPtr crs{proj_create_from_database(ctx, "EPSG", *it, PJ_CATEGORY_CRS, 0, nullptr)};
            if (!crs) {
                continue;
            }
            const char* name = proj_get_name(crs.get());
            if (name == nullptr) {
                continue;
            }
            out.push_back(VerticalName{name, code});
        }
        proj_string_list_destroy(codes);
        return out;
    }();
    return names;
}

}  // namespace

VerticalCrsLookup lookup_vertical_crs(const VerticalCrs& vertical) {
    VerticalCrsLookup lookup;
    if (!vertical.is_set()) {
        return lookup;
    }
    lookup.grid = vertical.grid;
    if (!vertical.name.empty()) {
        // A `VerticalCrs` may carry the authority code in `grid` ("EPSG:5773")
        // or the PROJ grid file name; neither identifies the vertical CRS, and
        // the name is what does.
        const std::string wanted = vertical.name;
        for (const VerticalName& entry : vertical_names()) {
            // Exact match first: "EGM96 height" must never resolve to
            // "EGM96 height (ftUS)" because of a substring rule.
            if (entry.name == wanted) {
                lookup.epsg = entry.epsg;
                lookup.proj_name = entry.name;
                return lookup;
            }
        }
    }
    // No authority name matched. That is not a failure here: PROJ can still
    // build a compound CRS from a name it knows, and a custom grid is handled
    // by `VerticalTransform::custom()` anyway. Reporting the name lets the
    // caller write the diagnostic.
    lookup.proj_name = vertical.name;
    return lookup;
}


namespace {

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

}  // namespace

VerticalCrs vertical_crs_from_text(const std::string& text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        throw ValueError("vertical CRS: the text is empty");
    }
    const std::size_t last = text.find_last_not_of(" \t\r\n");
    const std::string body = text.substr(first, last - first + 1);
    std::string digits = body;
    if (digits.size() > 5 && lower_ascii(digits.substr(0, 5)) == "epsg:") {
        digits = digits.substr(5);
        if (!digits.empty() && digits.front() == ':') {
            digits.erase(0, 1);
        }
    }
    const bool numeric = !digits.empty() && digits.size() < 9 &&
                         std::all_of(digits.begin(), digits.end(),
                                     [](unsigned char c) { return std::isdigit(c) != 0; });
    const int code = numeric ? std::atoi(digits.c_str()) : 0;
    const std::string wanted = lower_ascii(body);
    for (const VerticalName& entry : vertical_names()) {
        const bool match = numeric ? entry.epsg == code
                                   : (lower_ascii(entry.name) == wanted ||
                                      lower_ascii(entry.name) == wanted + " height");
        if (match) {
            VerticalCrs vertical;
            vertical.kind = VerticalCrs::Kind::GeoidModel;
            vertical.name = entry.name;
            return vertical;
        }
    }
    throw ValueError("vertical CRS '" + body +
                     "' is not an EPSG vertical CRS (use e.g. \"EPSG:5773\", \"EGM96\" or "
                     "\"EGM2008\")");
}

std::optional<VerticalCrsLookup> compound_vertical_component(const CoordinateSystem& cs) {
    if (cs.kind() != CrsKind::Compound) {
        return std::nullopt;
    }
    PJ_CONTEXT* ctx = thread_context();
    PjPtr compound{proj_create(ctx, cs.to_wkt().c_str())};
    if (!compound || proj_get_type(compound.get()) != PJ_TYPE_COMPOUND_CRS) {
        return std::nullopt;
    }
    PjPtr part{proj_crs_get_sub_crs(ctx, compound.get(), 1)};
    if (!part) {
        return std::nullopt;
    }
    VerticalCrsLookup out;
    if (const char* name = proj_get_name(part.get())) {
        out.proj_name = name;
    }
    const char* auth = proj_get_id_auth_name(part.get(), 0);
    const char* id = proj_get_id_code(part.get(), 0);
    if (auth != nullptr && id != nullptr && std::string(auth) == "EPSG") {
        out.epsg = std::atoi(id);
    }
    if (out.epsg == 0) {
        for (const VerticalName& entry : vertical_names()) {
            if (entry.name == out.proj_name) {
                out.epsg = entry.epsg;
                break;
            }
        }
    }
    return out;
}


std::optional<double> orthometric_height(double ellipsoidal_height_m, double lon_deg,
                                         double lat_deg, const GeoidGrid& geoid) {
    const std::optional<double> undulation = geoid.undulation(lon_deg, lat_deg);
    if (!undulation) {
        return std::nullopt;
    }
    return ellipsoidal_height_m - *undulation;
}

std::optional<double> ellipsoidal_height(double orthometric_height_m, double lon_deg,
                                         double lat_deg, const GeoidGrid& geoid) {
    const std::optional<double> undulation = geoid.undulation(lon_deg, lat_deg);
    if (!undulation) {
        return std::nullopt;
    }
    return orthometric_height_m + *undulation;
}

// ---------------------------------------------------------------------------
// VerticalTransform
// ---------------------------------------------------------------------------

namespace {

/// WKT for a horizontal CRS bound to a vertical one. PROJ's own way to combine
/// them without an authority code for the pair is a compound CRS object; the
/// string form is built here because CrsTransform speaks WKT.
std::string compound_wkt(PJ_CONTEXT* ctx, const CoordinateSystem& horizontal,
                         const VerticalCrs& vertical) {
    const VerticalCrsLookup lookup = lookup_vertical_crs(vertical);
    PjPtr vcrs;
    if (lookup.epsg != 0) {
        const std::string code = std::to_string(lookup.epsg);
        vcrs.reset(proj_create_from_database(ctx, "EPSG", code.c_str(), PJ_CATEGORY_CRS, 0,
                                             nullptr));
    }
    if (!vcrs && !vertical.name.empty()) {
        vcrs.reset(proj_create(ctx, vertical.name.c_str()));
    }
    if (!vcrs || proj_get_type(vcrs.get()) != PJ_TYPE_VERTICAL_CRS) {
        throw ValueError("vertical datum \"" + vertical.name + "\" is not an EPSG vertical CRS");
    }
    PjPtr hcrs{proj_create(ctx, horizontal.to_wkt().c_str())};
    if (!hcrs) {
        throw ValueError("cannot read the horizontal CRS \"" + horizontal.name() + "\": " +
                         proj_error(ctx));
    }
    // A compound CRS pairs a HORIZONTAL 2D CRS with a vertical one. A 3D
    // geographic horizontal (EPSG:4979) already carries an ellipsoidal height,
    // and PROJ refuses the combination (18-005r5 3.4), so demote it first: the
    // vertical CRS supplies the height axis.
    if (proj_get_type(hcrs.get()) == PJ_TYPE_GEOGRAPHIC_3D_CRS) {
        PjPtr flat{proj_crs_demote_to_2D(ctx, nullptr, hcrs.get())};
        if (!flat) {
            throw ValueError("cannot reduce the horizontal CRS \"" + horizontal.name() +
                             "\" to two dimensions: " + proj_error(ctx));
        }
        hcrs = std::move(flat);
    }
    const std::string name = horizontal.name() + " + " + vertical.name;
    PjPtr compound{proj_create_compound_crs(ctx, name.c_str(), hcrs.get(), vcrs.get())};
    if (!compound) {
        throw ValueError("cannot form the compound CRS \"" + name + "\": " + proj_error(ctx));
    }
    const char* text = proj_as_wkt(ctx, compound.get(), PJ_WKT2_2019, nullptr);
    if (text == nullptr) {
        throw ValueError("PROJ cannot write the compound CRS \"" + name + "\" as WKT");
    }
    return std::string(text);
}

}  // namespace

std::string compound_crs_wkt(const CoordinateSystem& horizontal, const VerticalCrs& vertical) {
    return compound_wkt(thread_context(), horizontal, vertical);
}


struct VerticalTransform::Impl {
    enum class Mode { Compound, Custom };

    Mode mode = Mode::Compound;
    /// Compound mode: the two compound CRSs, resolved at create() so a missing
    /// grid fails there. The transform between them is CrsTransform's.
    CrsTransform compound;
    /// Custom mode: the horizontal transform, the geoid, and the two
    /// ellipsoidal<->geographic bridges used to evaluate it.
    CrsTransform horizontal;
    std::shared_ptr<const GeoidGrid> geoid;
    CrsTransform src_to_geographic;
    CrsTransform dst_to_geographic;
    bool src_orthometric = false;
    bool dst_orthometric = false;
    /// The source's and target's constant offsets (VerticalCrs::offset_m).
    ///
    /// The offset is what `VerticalCrs` documents: a constant applied after the
    /// grid, i.e. the datum reads `h - N + offset`. Converting through the grid:
    ///   source side, orthometric -> ellipsoidal:  h = H - offset_src + N
    ///   target side, ellipsoidal -> orthometric:  H = h - N + offset_dst
    /// which is exactly `ellipsoidal_height(H - offset)` / `orthometric_height(h)
    /// + offset`. An offset of 0 (the default) is the plain H = h - N relation,
    /// and the two sides cancel exactly on a round trip.
    double src_offset_m = 0.0;
    double dst_offset_m = 0.0;
    std::string description;

    /// lon/lat for the geoid at a source-side point, nullopt when the point
    /// cannot be brought to the geographic CRS the geoid is referred to.
    std::optional<std::pair<double, double>> geographic_at(const CrsTransform& to_geo,
                                                          const CrsPoint& point) const {
        const std::optional<CrsPoint> geo = to_geo.forward(point);
        if (!geo) {
            return std::nullopt;
        }
        // Visualisation order throughout: x = lon, y = lat.
        return std::make_pair(geo->x, geo->y);
    }
};

VerticalTransform::VerticalTransform(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}

const CrsTransform& VerticalTransform::horizontal() const {
    static const CrsTransform kEmpty;
    if (!impl_) {
        return kEmpty;
    }
    return impl_->mode == Impl::Mode::Compound ? impl_->compound : impl_->horizontal;
}

namespace {

/// The vertical component of a CRS, or a default-constructed one (ellipsoidal)
/// when none is attached.
VerticalCrs vertical_of(const CoordinateSystem& cs) {
    const std::optional<VerticalCrs> vertical = cs.vertical();
    return vertical ? *vertical : VerticalCrs{};
}

/// WKT for `horizontal`, carrying `vertical` when one is set. This is where the
/// vertical component becomes part of the CRS PROJ sees: `CoordinateSystem`
/// keeps it beside the WKT rather than inside it, so a compound pair has to be
/// assembled here.
std::string wkt_with_vertical(PJ_CONTEXT* ctx, const CoordinateSystem& horizontal,
                              const VerticalCrs& vertical) {
    if (vertical.kind == VerticalCrs::Kind::Ellipsoidal) {
        return horizontal.to_wkt();
    }
    return compound_wkt(ctx, horizontal, vertical);
}

/// A pair of CRSs for the compound pipeline, from two horizontal CRSs each
/// carrying (or not) its vertical datum.
std::pair<CoordinateSystem, CoordinateSystem> compound_pair(const CoordinateSystem& src,
                                                            const CoordinateSystem& dst) {
    PJ_CONTEXT* ctx = thread_context();
    const CoordinateSystem src_c{CoordinateSystem::from_wkt(
        wkt_with_vertical(ctx, src, vertical_of(src)))};
    const CoordinateSystem dst_c{CoordinateSystem::from_wkt(
        wkt_with_vertical(ctx, dst, vertical_of(dst)))};
    return {src_c, dst_c};
}

}  // namespace

/// Second line of defence after `require_operation_grids`: PROJ's own answer
/// about grid availability can disagree with what it then applies, so for each
/// side that has a vertical datum, a geographic-to-geographic compound pair is
/// sampled at points spread over the globe. When a geoid is expected (a candidate
/// operation reads a grid) it must move at least one of them; a zero shift
/// everywhere means PROJ dropped the grid and heights would silently not change.
void require_geoid_applied(const CoordinateSystem& side, const VerticalCrs& vertical) {
    if (vertical.kind == VerticalCrs::Kind::Ellipsoidal) {
        return;
    }
    const CoordinateSystem geographic = CoordinateSystem::from_epsg(4979);
    const auto [orthometric, ellipsoidal] = compound_pair(geographic.with_vertical(vertical), geographic);
    if (!operation_uses_grid(orthometric, ellipsoidal)) {
        return;
    }
    const CrsTransform probe = CrsTransform::create(orthometric, ellipsoidal);
    for (const auto& [lon, lat] : {std::pair{10.0, 45.0}, std::pair{-100.0, 40.0},
                                   std::pair{100.0, -30.0}, std::pair{-60.0, -15.0},
                                   std::pair{20.0, 0.0}}) {
        const std::optional<CrsPoint> moved = probe.forward(CrsPoint{lon, lat, 0.0});
        if (moved && std::isfinite(moved->z) && std::abs(moved->z) > 1e-6) {
            return;
        }
    }
    throw Error("PROJ applies no geoid shift between \"" + vertical.name + "\" and the ellipsoid "
                "for \"" + side.name() + "\": the geoid grid is not found, so heights would "
                "silently not change. Get the grid with `projsync` (or install proj-data) and "
                "put it in a directory on PROJ_DATA or in the engine's data directory");
}

VerticalTransform VerticalTransform::compound(const CoordinateSystem& src,
                                              const CoordinateSystem& dst,
                                              const TransformOptions& options) {
    const VerticalCrs src_vertical = vertical_of(src);
    const VerticalCrs dst_vertical = vertical_of(dst);
    if (src_vertical.kind == VerticalCrs::Kind::Ellipsoidal &&
        dst_vertical.kind == VerticalCrs::Kind::Ellipsoidal) {
        throw ValueError("a compound transform needs a vertical datum on at least one side");
    }
    // A compound CRS needs an EPSG (or at least an authority) code for its
    // vertical half, because that is the only way PROJ can pick the geoid
    // operation; a custom grid goes through custom().
    for (const CoordinateSystem* side : {&src, &dst}) {
        const VerticalCrs vertical = vertical_of(*side);
        if (vertical.kind == VerticalCrs::Kind::Ellipsoidal) {
            continue;
        }
        if (lookup_vertical_crs(vertical).epsg == 0) {
            throw ValueError("vertical datum \"" + vertical.name +
                             "\" has no EPSG code; use VerticalTransform::custom() with a geoid "
                             "grid");
        }
    }
    auto impl = std::make_shared<Impl>();
    impl->mode = Impl::Mode::Compound;
    const auto [src_compound, dst_compound] = compound_pair(src, dst);
    require_operation_grids(src_compound, dst_compound);
    require_geoid_applied(src, src_vertical);
    require_geoid_applied(dst, dst_vertical);
    impl->compound = CrsTransform::create(src_compound, dst_compound, options);
    // The offsets are applied around PROJ's pipeline, so which side has a
    // vertical datum at all is recorded here as well.
    impl->src_orthometric = src_vertical.is_set();
    impl->dst_orthometric = dst_vertical.is_set();
    impl->src_offset_m = src_vertical.offset_m;
    impl->dst_offset_m = dst_vertical.offset_m;
    impl->description = src.name() + " -> " + dst.name();
    return VerticalTransform(std::move(impl));
}

VerticalTransform VerticalTransform::custom(const CoordinateSystem& src,
                                            const CoordinateSystem& dst,
                                            const VerticalCrs& src_vertical,
                                            const VerticalCrs& dst_vertical,
                                            std::shared_ptr<const GeoidGrid> geoid,
                                            const CoordinateSystem& geographic_crs,
                                            const TransformOptions& options) {
    const bool src_ortho = src_vertical.kind != VerticalCrs::Kind::Ellipsoidal;
    const bool dst_ortho = dst_vertical.kind != VerticalCrs::Kind::Ellipsoidal;
    if (!src_ortho && !dst_ortho) {
        throw ValueError("a custom vertical transform needs a vertical datum on at least one side");
    }
    if ((src_ortho || dst_ortho) && !geoid) {
        throw ValueError("a custom vertical transform needs a geoid grid");
    }
    auto impl = std::make_shared<Impl>();
    impl->mode = Impl::Mode::Custom;
    // The horizontal transform is built from the two CRSs' *horizontal* parts:
    // CrsTransform::to_wkt() emits the horizontal WKT, and the vertical datum
    // is applied here around it. That is the whole difference from the
    // compound route, where PROJ owns the shift.
    impl->horizontal = CrsTransform::create(src, dst, options);
    impl->geoid = std::move(geoid);
    impl->src_orthometric = src_ortho;
    impl->dst_orthometric = dst_ortho;
    // A datum's constant offset is part of the datum, not of the grid, so it is
    // applied around the geoid on the side that declares it.
    impl->src_offset_m = src_vertical.offset_m;
    impl->dst_offset_m = dst_vertical.offset_m;
    // The geoid is a function of lon/lat, so each side that needs it gets a
    // transform to the geographic CRS it is referred to. An already-geographic
    // side is its own bridge (CrsTransform short-circuits equal CRSs).
    if (src_ortho) {
        impl->src_to_geographic = CrsTransform::create(src, geographic_crs, options);
    }
    if (dst_ortho) {
        impl->dst_to_geographic = CrsTransform::create(dst, geographic_crs, options);
    }
    // Read the path from the moved-to owner: `geoid` is empty after the move
    // above, so `geoid->path()` would dereference a null shared_ptr.
    impl->description = "custom geoid " + impl->geoid->path();
    return VerticalTransform(std::move(impl));
}

std::optional<CrsPoint> VerticalTransform::forward(const CrsPoint& point) const {
    if (!impl_) {
        return std::nullopt;
    }
    if (impl_->mode == Impl::Mode::Compound) {
        // PROJ's own pipeline already carries the geoid step, so the height it
        // returns is in the target's vertical datum. A constant offset is not
        // part of that pipeline, so it is applied around it with the same
        // convention as custom(): the datum reads h - N + offset.
        if (impl_->src_offset_m == 0.0 && impl_->dst_offset_m == 0.0) {
            return impl_->compound.forward(point);
        }
        CrsPoint in = point;
        if (impl_->src_orthometric) {
            in.z -= impl_->src_offset_m;
        }
        const std::optional<CrsPoint> out = impl_->compound.forward(in);
        if (!out) {
            return std::nullopt;
        }
        CrsPoint shifted = *out;
        if (impl_->dst_orthometric) {
            shifted.z += impl_->dst_offset_m;
        }
        return shifted;
    }
    // Custom mode, source -> target:
    //   1. orthometric -> ellipsoidal at the source (h = H - offset_src + N);
    //   2. horizontal transform (ellipsoidal heights travel through it);
    //   3. ellipsoidal -> orthometric at the target (H = h - N + offset_dst).
    CrsPoint start = point;
    if (impl_->src_orthometric) {
        const auto lonlat = impl_->geographic_at(impl_->src_to_geographic, point);
        if (!lonlat) {
            return std::nullopt;
        }
        // The source datum reads `h - N + offset`, so its offset is removed
        // before the grid's undulation is added.
        const std::optional<double> height = ellipsoidal_height(
            point.z - impl_->src_offset_m, lonlat->first, lonlat->second, *impl_->geoid);
        if (!height) {
            return std::nullopt;  // outside the geoid's coverage
        }
        start.z = *height;
    }
    const std::optional<CrsPoint> moved = impl_->horizontal.forward(start);
    if (!moved) {
        return std::nullopt;
    }
    if (!impl_->dst_orthometric) {
        return moved;
    }
    const auto lonlat = impl_->geographic_at(impl_->dst_to_geographic, *moved);
    if (!lonlat) {
        return std::nullopt;
    }
    const std::optional<double> height =
        orthometric_height(moved->z, lonlat->first, lonlat->second, *impl_->geoid);
    if (!height) {
        return std::nullopt;
    }
    CrsPoint out = *moved;
    // The target datum reads `h - N + offset`.
    out.z = *height + impl_->dst_offset_m;
    return out;
}

std::optional<CrsPoint> VerticalTransform::inverse(const CrsPoint& point) const {
    if (!impl_) {
        return std::nullopt;
    }
    if (impl_->mode == Impl::Mode::Compound) {
        if (impl_->src_offset_m == 0.0 && impl_->dst_offset_m == 0.0) {
            return impl_->compound.try_inverse(point);
        }
        CrsPoint in = point;
        if (impl_->dst_orthometric) {
            in.z -= impl_->dst_offset_m;
        }
        const std::optional<CrsPoint> out = impl_->compound.try_inverse(in);
        if (!out) {
            return std::nullopt;
        }
        CrsPoint shifted = *out;
        if (impl_->src_orthometric) {
            shifted.z += impl_->src_offset_m;
        }
        return shifted;
    }
    CrsPoint start = point;
    if (impl_->dst_orthometric) {
        const auto lonlat = impl_->geographic_at(impl_->dst_to_geographic, point);
        if (!lonlat) {
            return std::nullopt;
        }
        const std::optional<double> height = ellipsoidal_height(
            point.z - impl_->dst_offset_m, lonlat->first, lonlat->second, *impl_->geoid);
        if (!height) {
            return std::nullopt;
        }
        start.z = *height;
    }
    const std::optional<CrsPoint> moved = impl_->horizontal.try_inverse(start);
    if (!moved) {
        return std::nullopt;
    }
    if (!impl_->src_orthometric) {
        return moved;
    }
    const auto lonlat = impl_->geographic_at(impl_->src_to_geographic, *moved);
    if (!lonlat) {
        return std::nullopt;
    }
    const std::optional<double> height =
        orthometric_height(moved->z, lonlat->first, lonlat->second, *impl_->geoid);
    if (!height) {
        return std::nullopt;
    }
    CrsPoint out = *moved;
    out.z = *height + impl_->src_offset_m;
    return out;
}

const std::string& VerticalTransform::description() const {
    static const std::string kInvalid = "invalid";
    return impl_ ? impl_->description : kInvalid;
}

}  // namespace alphashape::crs
