#include "common/algorithm/match/hamming_kernels.hpp"

#include <algorithm>
#include <atomic>
#include <bit>

#if defined(__x86_64__) || defined(_M_X64)
#define ALPHASHAPE_HAMMING_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#define ALPHASHAPE_HAMMING_ARM64 1
#if defined(__ARM_NEON) || defined(_M_ARM64)
#include <arm_neon.h>
#define ALPHASHAPE_HAMMING_NEON 1
#endif
#endif

// Per-function ISA targets: GCC and Clang (including clang-cl) compile the
// wider kernels without a global -m flag; plain MSVC needs nothing.
#if defined(ALPHASHAPE_HAMMING_X86) && (defined(__GNUC__) || defined(__clang__))
#define ALPHASHAPE_TARGET(spec) __attribute__((target(spec)))
#else
#define ALPHASHAPE_TARGET(spec)
#endif

namespace alphashape::match {
namespace {

constexpr std::size_t kWords = kHammingWords;

void row_scalar(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
                std::uint16_t* out) {
    for (std::size_t j = 0; j < count; ++j) {
        const std::uint64_t* key = keys + j * kWords;
        int distance = 0;
        for (std::size_t word = 0; word < kWords; ++word) {
            distance += std::popcount(query[word] ^ key[word]);
        }
        out[j] = static_cast<std::uint16_t>(distance);
    }
}

#if defined(ALPHASHAPE_HAMMING_X86)

#define pop64(x) static_cast<std::uint64_t>(_mm_popcnt_u64(x))

ALPHASHAPE_TARGET("popcnt")
void row_popcnt(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
                std::uint16_t* out) {
    for (std::size_t j = 0; j < count; ++j) {
        const std::uint64_t* key = keys + j * kWords;
        std::uint64_t d0 = pop64(query[0] ^ key[0]);
        std::uint64_t d1 = pop64(query[1] ^ key[1]);
        std::uint64_t d2 = pop64(query[2] ^ key[2]);
        std::uint64_t d3 = pop64(query[3] ^ key[3]);
        d0 += pop64(query[4] ^ key[4]);
        d1 += pop64(query[5] ^ key[5]);
        d2 += pop64(query[6] ^ key[6]);
        d3 += pop64(query[7] ^ key[7]);
        out[j] = static_cast<std::uint16_t>((d0 + d1) + (d2 + d3));
    }
}

ALPHASHAPE_TARGET("avx2")
void row_avx2(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
              std::uint16_t* out) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1,
                                         2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query));
    const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query + 4));
    for (std::size_t j = 0; j < count; ++j) {
        const std::uint64_t* key = keys + j * kWords;
        const __m256i x0 =
            _mm256_xor_si256(q0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(key)));
        const __m256i x1 =
            _mm256_xor_si256(q1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(key + 4)));
        // Per-byte popcount through two 4-bit table lookups; each byte holds
        // at most 8, two vectors at most 16, so bytes cannot overflow.
        const __m256i c0 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(x0, low_mask)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x0, 4), low_mask)));
        const __m256i c1 = _mm256_add_epi8(
            _mm256_shuffle_epi8(lut, _mm256_and_si256(x1, low_mask)),
            _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x1, 4), low_mask)));
        const __m256i sums = _mm256_sad_epu8(_mm256_add_epi8(c0, c1), zero);  // 4 x u64
        const __m128i folded =
            _mm_add_epi64(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
        const __m128i total = _mm_add_epi64(folded, _mm_unpackhi_epi64(folded, folded));
        out[j] = static_cast<std::uint16_t>(_mm_cvtsi128_si32(total));
    }
}

#undef pop64

struct CpuFeatures {
    bool popcnt = false;
    bool avx2 = false;
};

#if defined(_MSC_VER)
void cpuid_count(unsigned leaf, unsigned sub, unsigned (&r)[4]) {
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(sub));
    for (int i = 0; i < 4; ++i) r[i] = static_cast<unsigned>(regs[i]);
}
#else
void cpuid_count(unsigned leaf, unsigned sub, unsigned (&r)[4]) {
    r[0] = r[1] = r[2] = r[3] = 0;
    __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
}
#endif

ALPHASHAPE_TARGET("xsave")
unsigned long long read_xcr0() {
    return static_cast<unsigned long long>(_xgetbv(0));
}

CpuFeatures detect_cpu() {
    CpuFeatures features;
    unsigned r[4];
    cpuid_count(0, 0, r);
    const unsigned max_leaf = r[0];
    if (max_leaf < 1) return features;
    cpuid_count(1, 0, r);
    features.popcnt = (r[2] & (1U << 23)) != 0;
    const bool osxsave = (r[2] & (1U << 27)) != 0;
    const bool avx = (r[2] & (1U << 28)) != 0;
    if (features.popcnt && osxsave && avx && max_leaf >= 7) {
        if ((read_xcr0() & 0x6U) == 0x6U) {  // OS saves XMM and YMM state
            cpuid_count(7, 0, r);
            features.avx2 = (r[1] & (1U << 5)) != 0;
        }
    }
    return features;
}

#endif  // ALPHASHAPE_HAMMING_X86

#if defined(ALPHASHAPE_HAMMING_NEON)

void row_neon(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
              std::uint16_t* out) {
    const uint8x16_t q0 = vld1q_u8(reinterpret_cast<const std::uint8_t*>(query));
    const uint8x16_t q1 = vld1q_u8(reinterpret_cast<const std::uint8_t*>(query + 2));
    const uint8x16_t q2 = vld1q_u8(reinterpret_cast<const std::uint8_t*>(query + 4));
    const uint8x16_t q3 = vld1q_u8(reinterpret_cast<const std::uint8_t*>(query + 6));
    for (std::size_t j = 0; j < count; ++j) {
        const std::uint8_t* key = reinterpret_cast<const std::uint8_t*>(keys + j * kWords);
        const uint8x16_t c0 = vcntq_u8(veorq_u8(q0, vld1q_u8(key)));
        const uint8x16_t c1 = vcntq_u8(veorq_u8(q1, vld1q_u8(key + 16)));
        const uint8x16_t c2 = vcntq_u8(veorq_u8(q2, vld1q_u8(key + 32)));
        const uint8x16_t c3 = vcntq_u8(veorq_u8(q3, vld1q_u8(key + 48)));
        // Bytes hold at most 8 each; four vectors sum to at most 32.
        const uint8x16_t sum = vaddq_u8(vaddq_u8(c0, c1), vaddq_u8(c2, c3));
        out[j] = static_cast<std::uint16_t>(vaddlvq_u8(sum));
    }
}

#endif

struct Table {
    bool popcnt = false;
    bool avx2 = false;
    bool neon = false;
};

const Table& hardware() {
    static const Table table = [] {
        Table t;
#if defined(ALPHASHAPE_HAMMING_X86)
        const CpuFeatures features = detect_cpu();
        t.popcnt = features.popcnt;
        t.avx2 = features.avx2;
#endif
#if defined(ALPHASHAPE_HAMMING_NEON)
        t.neon = true;  // Advanced SIMD is mandatory on AArch64
#endif
        return t;
    }();
    return table;
}

bool usable(HammingIsa isa) {
    switch (isa) {
        case HammingIsa::Scalar: return true;
        case HammingIsa::Popcnt: return hardware().popcnt;
        case HammingIsa::Avx2: return hardware().avx2;
        case HammingIsa::Neon: return hardware().neon;
    }
    return false;
}

HammingIsa best_under(HammingIsa cap) {
    // Highest usable tier whose rank does not exceed the cap's, so a Popcnt
    // cap never yields AVX2 and a Scalar cap always yields Scalar. Neon is its
    // own family and ranks with Avx2.
    const int rank_cap = static_cast<int>(cap);
    constexpr HammingIsa order[] = {HammingIsa::Neon, HammingIsa::Avx2, HammingIsa::Popcnt};
    for (HammingIsa candidate : order) {
        if (static_cast<int>(candidate) <= rank_cap && usable(candidate)) return candidate;
    }
    return HammingIsa::Scalar;
}

std::atomic<int> g_cap{static_cast<int>(HammingIsa::Neon)};  // no cap

}  // namespace

const char* hamming_isa_name(HammingIsa isa) {
    switch (isa) {
        case HammingIsa::Scalar: return "scalar";
        case HammingIsa::Popcnt: return "popcnt";
        case HammingIsa::Avx2: return "avx2";
        case HammingIsa::Neon: return "neon";
    }
    return "scalar";
}

std::vector<HammingIsa> hamming_available_isas() {
    std::vector<HammingIsa> result{HammingIsa::Scalar};
    for (HammingIsa isa : {HammingIsa::Popcnt, HammingIsa::Avx2, HammingIsa::Neon}) {
        if (usable(isa)) result.push_back(isa);
    }
    return result;
}

HammingIsa hamming_active_isa() {
    return best_under(static_cast<HammingIsa>(g_cap.load(std::memory_order_relaxed)));
}

HammingIsa hamming_set_isa_cap(HammingIsa isa) {
    return static_cast<HammingIsa>(g_cap.exchange(static_cast<int>(isa)));
}

void hamming_row_isa(HammingIsa isa, const std::uint64_t* query, const std::uint64_t* keys,
                     std::size_t count, std::uint16_t* out) {
    switch (isa) {
#if defined(ALPHASHAPE_HAMMING_X86)
        case HammingIsa::Popcnt: row_popcnt(query, keys, count, out); return;
        case HammingIsa::Avx2: row_avx2(query, keys, count, out); return;
#endif
#if defined(ALPHASHAPE_HAMMING_NEON)
        case HammingIsa::Neon: row_neon(query, keys, count, out); return;
#endif
        default: break;
    }
    row_scalar(query, keys, count, out);
}

void hamming_row(const std::uint64_t* query, const std::uint64_t* keys, std::size_t count,
                 std::uint16_t* out) {
    hamming_row_isa(hamming_active_isa(), query, keys, count, out);
}

}  // namespace alphashape::match
