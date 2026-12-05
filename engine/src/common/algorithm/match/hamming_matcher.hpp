#pragma once

// Brute-force binary descriptor matching in Hamming space.
//
// M-LDB descriptors are stored at 63 bytes (504 bits) and matched with a
// 2-nearest-neighbour Hamming search plus Lowe's 2004 ratio test: our own
// implementation, published technique only.

#include <cstdint>
#include <string_view>
#include <vector>

#include "common/algorithm/match/descriptor_tree.hpp"
#include "common/core/types.hpp"

namespace alphashape::match {

/// Matching parameters. The defaults mirror Metashape's public Python API
/// (ratio 0.8, cross-check on) so scripts read the same.
/// How the 2-nearest-neighbour search is carried out.
enum class MatchEngine {
    Auto,        ///< brute force for small sets, HCTree / RKDTree above (see build_default)
    BruteForce,  ///< exact linear scan
    KdTree,      ///< single randomised k-d tree
    RkdTree,     ///< randomised k-d tree family
    HcTree,      ///< hashed multi-table index
};

/// Lower-case name ("auto", "bruteforce", "kdtree", "rkdtree", "hctree").
const char* match_engine_name(MatchEngine engine);
/// Parses a name from match_engine_name(); returns false (leaving `out`) otherwise.
bool parse_match_engine(std::string_view name, MatchEngine& out);

struct MatchOptions {
    float ratio = 0.8F;        ///< Lowe 2004's published value: accept best < ratio * second
    bool cross_check = true;   ///< keep only mutual best matches
    int max_distance = 0;      ///< reject best distance > this; 0 = no absolute cap
    MatchEngine engine = MatchEngine::BruteForce;  ///< exact by default; indices are opt-in
    int checks = 256;          ///< leaf budget per query for the tree engines
    std::uint64_t seed = 0x5eed;  ///< tree construction seed (tree engines only)
};

/// Brute-force 2-NN in Hamming space over 504-bit (63-byte) descriptors.
/// Returns (index_a, index_b) pairs sorted by index_a. A query with fewer than
/// two candidates in `b` cannot pass the ratio test and is never matched.
std::vector<KeypointMatch> match_descriptors(const std::vector<Descriptor>& a,
                                             const std::vector<Descriptor>& b,
                                             const MatchOptions& options);

/// Same matching rule with prebuilt indices: `index_a` was built over `a` and
/// `index_b` over `b` (one index per camera can be reused across pairs).
/// `index_a` is only used for the cross-check and is ignored when it is off.
/// `options.engine`, `checks` and `seed` do not apply (the indices decide).
std::vector<KeypointMatch> match_descriptors(const std::vector<Descriptor>& a,
                                             const DescriptorIndex& index_a,
                                             const std::vector<Descriptor>& b,
                                             const DescriptorIndex& index_b,
                                             const MatchOptions& options);

/// Hamming distance between two descriptors: the number of differing bits.
int hamming(const Descriptor& x, const Descriptor& y);

}  // namespace alphashape::match
