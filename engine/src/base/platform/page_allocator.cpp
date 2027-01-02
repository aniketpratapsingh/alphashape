#include "base/platform/page_allocator.hpp"

#include <atomic>

#if defined(__APPLE__)
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define ALPHASHAPE_PAGE_BACKED_OFF 1
#endif
#endif
#if defined(ALPHASHAPE_SANITIZED_BUILD)
#define ALPHASHAPE_PAGE_BACKED_OFF 1
#endif
#if !defined(ALPHASHAPE_PAGE_BACKED_OFF)
#define ALPHASHAPE_PAGE_BACKED_ON 1
#include <mach/mach.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#endif

namespace alphashape::platform {

#if defined(ALPHASHAPE_PAGE_BACKED_ON)
namespace {

std::atomic<std::size_t> g_mapped{0};

std::size_t round_to_page(std::size_t bytes) {
    const auto page = static_cast<std::size_t>(::getpagesize());
    return (bytes + page - 1) & ~(page - 1);
}

}  // namespace

void* page_backed_allocate(std::size_t bytes) {
    if (bytes >= kPageBackedThreshold) {
        const std::size_t mapped = round_to_page(bytes);
        void* const block =
            ::mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE,
                   VM_MAKE_TAG(VM_MEMORY_APPLICATION_SPECIFIC_1), 0);
        if (block == MAP_FAILED) {
            throw std::bad_alloc();
        }
        g_mapped.fetch_add(mapped, std::memory_order_relaxed);
        return block;
    }
    return ::operator new(bytes);
}

void page_backed_deallocate(void* ptr, std::size_t bytes) noexcept {
    if (ptr == nullptr) {
        return;
    }
    if (bytes >= kPageBackedThreshold) {
        const std::size_t mapped = round_to_page(bytes);
        ::munmap(ptr, mapped);
        g_mapped.fetch_sub(mapped, std::memory_order_relaxed);
        return;
    }
    ::operator delete(ptr);
}

std::size_t page_backed_bytes() noexcept { return g_mapped.load(std::memory_order_relaxed); }
bool page_backed_active() noexcept { return true; }

#else

void* page_backed_allocate(std::size_t bytes) { return ::operator new(bytes); }
void page_backed_deallocate(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
std::size_t page_backed_bytes() noexcept { return 0; }
bool page_backed_active() noexcept { return false; }

#endif

}  // namespace alphashape::platform
