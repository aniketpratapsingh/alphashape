#pragma once

// An allocator for large transient working buffers.
//
// On macOS libmalloc serves requests of roughly 128 KB to 8 MB from its "medium"
// zone. A freed block there is marked reusable but its pages stay mapped, and
// malloc_zone_pressure_relief() does not release them, so after a long loop over
// large temporaries (the orthomosaic blocks) the resident count sits far above
// what the process holds and changes from run to run. PageBackedAllocator serves
// a request of kPageBackedThreshold bytes or more straight from an anonymous
// mapping and unmaps it on deallocation, so a free gives the pages back at once.
// Smaller requests, other platforms and sanitizer builds use operator new and
// delete, exactly like std::allocator.
//
// Memory obtained from it must be returned through it (a container that names
// it does), which is why nothing here replaces the global allocation functions.

#include <cstddef>
#include <limits>
#include <new>
#include <type_traits>
#include <vector>

namespace alphashape::platform {

/// Requests of at least this many bytes are mapped directly on macOS.
constexpr std::size_t kPageBackedThreshold = 128 * 1024;

/// Allocate `bytes` (> 0); throws std::bad_alloc on failure.
void* page_backed_allocate(std::size_t bytes);

/// Release a block from page_backed_allocate() of the same `bytes`.
void page_backed_deallocate(void* ptr, std::size_t bytes) noexcept;

/// Bytes currently mapped through the allocator (0 where it only forwards to new).
std::size_t page_backed_bytes() noexcept;

/// True when large requests are served from mappings in this build.
bool page_backed_active() noexcept;

template <class T>
struct PageBackedAllocator {
    static_assert(alignof(T) <= 16, "over-aligned types are not supported");
    using value_type = T;
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::true_type;

    PageBackedAllocator() noexcept = default;
    template <class U>
    PageBackedAllocator(const PageBackedAllocator<U>&) noexcept {}

    T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length();
        }
        return static_cast<T*>(page_backed_allocate(count * sizeof(T)));
    }
    void deallocate(T* ptr, std::size_t count) noexcept {
        page_backed_deallocate(ptr, count * sizeof(T));
    }

    template <class U>
    bool operator==(const PageBackedAllocator<U>&) const noexcept {
        return true;
    }
    template <class U>
    bool operator!=(const PageBackedAllocator<U>&) const noexcept {
        return false;
    }
};

/// A std::vector whose large buffers are page-backed.
template <class T>
using PageVector = std::vector<T, PageBackedAllocator<T>>;

}  // namespace alphashape::platform
