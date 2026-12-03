#include "base/platform/tcp.hpp"

#include <cerrno>
#include <cstring>
#include <utility>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace alphashape::platform {
namespace {

#if defined(_WIN32)
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidNative = INVALID_SOCKET;

void ensure_network_started() {
    static const bool started = [] {
        WSADATA data;
        return ::WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }();
    (void)started;
}

std::string last_error_text() { return "socket error " + std::to_string(::WSAGetLastError()); }

void close_native(NativeSocket s) { ::closesocket(s); }

bool set_blocking(NativeSocket s, bool blocking) {
    u_long mode = blocking ? 0UL : 1UL;
    return ::ioctlsocket(s, static_cast<long>(FIONBIO), &mode) == 0;
}

int poll_one(NativeSocket s, bool for_write, int timeout_ms) {
    WSAPOLLFD fd;
    fd.fd = s;
    fd.events = for_write ? POLLWRNORM : POLLRDNORM;
    fd.revents = 0;
    return ::WSAPoll(&fd, 1, timeout_ms);
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidNative = -1;

void ensure_network_started() {}

std::string last_error_text() { return std::strerror(errno); }

void close_native(NativeSocket s) { ::close(s); }

bool set_blocking(NativeSocket s, bool blocking) {
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) {
        return false;
    }
    const int wanted = blocking ? (flags & ~O_NONBLOCK) : (flags | O_NONBLOCK);
    return ::fcntl(s, F_SETFL, wanted) == 0;
}

int poll_one(NativeSocket s, bool for_write, int timeout_ms) {
    pollfd fd{};
    fd.fd = s;
    fd.events = static_cast<short>(for_write ? POLLOUT : POLLIN);
    fd.revents = 0;
    int result = -1;
    do {
        result = ::poll(&fd, 1, timeout_ms);
    } while (result < 0 && errno == EINTR);
    return result;
}
#endif

NativeSocket native(std::int64_t handle) { return static_cast<NativeSocket>(handle); }
std::int64_t wrap(NativeSocket s) { return static_cast<std::int64_t>(s); }

void suppress_sigpipe(NativeSocket s) {
#if defined(SO_NOSIGPIPE)
    int one = 1;
    ::setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one),
                 static_cast<socklen_t>(sizeof(one)));
#else
    (void)s;
#endif
}

}  // namespace

// ---- TcpSocket ----

TcpSocket::~TcpSocket() { close(); }

TcpSocket::TcpSocket(TcpSocket&& other) noexcept : handle_(other.handle_) { other.handle_ = -1; }

TcpSocket& TcpSocket::operator=(TcpSocket&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        other.handle_ = -1;
    }
    return *this;
}

void TcpSocket::close() {
    if (handle_ >= 0) {
        close_native(native(handle_));
        handle_ = -1;
    }
}

TcpSocket TcpSocket::connect(const std::string& host, int port, int timeout_ms,
                             std::string& error) {
    ensure_network_started();
    TcpSocket result;
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* list = nullptr;
    const std::string service = std::to_string(port);
    const int status = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &list);
    if (status != 0 || list == nullptr) {
        error = "cannot resolve host '" + host + "'";
        return result;
    }
    std::string last_failure = "no address";
    for (const addrinfo* entry = list; entry != nullptr; entry = entry->ai_next) {
        const NativeSocket s = ::socket(entry->ai_family, entry->ai_socktype, entry->ai_protocol);
        if (s == kInvalidNative) {
            last_failure = last_error_text();
            continue;
        }
        suppress_sigpipe(s);
        if (!set_blocking(s, false)) {
            last_failure = last_error_text();
            close_native(s);
            continue;
        }
        const int rc = ::connect(s, entry->ai_addr, static_cast<socklen_t>(entry->ai_addrlen));
        bool connected = (rc == 0);
        if (!connected) {
            // Non-blocking connect: wait for writability, then read SO_ERROR.
            if (poll_one(s, true, timeout_ms) > 0) {
                int so_error = 0;
                socklen_t length = static_cast<socklen_t>(sizeof(so_error));
                if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_error),
                                 &length) == 0 &&
                    so_error == 0) {
                    connected = true;
                } else {
                    last_failure = "connection refused";
                }
            } else {
                last_failure = "connection timed out";
            }
        }
        if (connected && set_blocking(s, true)) {
            result.handle_ = wrap(s);
            break;
        }
        close_native(s);
    }
    ::freeaddrinfo(list);
    if (!result.valid()) {
        error = "cannot connect to " + host + ":" + service + " (" + last_failure + ")";
    }
    return result;
}

bool TcpSocket::send_all(const void* data, std::size_t size) {
    if (!valid()) {
        return false;
    }
    const char* bytes = static_cast<const char*>(data);
    std::size_t sent = 0;
    while (sent < size) {
#if defined(_WIN32)
        const int n = ::send(native(handle_), bytes + sent, static_cast<int>(size - sent), 0);
#elif defined(MSG_NOSIGNAL)
        const ssize_t n = ::send(native(handle_), bytes + sent, size - sent, MSG_NOSIGNAL);
#else
        const ssize_t n = ::send(native(handle_), bytes + sent, size - sent, 0);
#endif
        if (n < 0) {
#if !defined(_WIN32)
            if (errno == EINTR) {
                continue;
            }
#endif
            return false;
        }
        if (n == 0) {
            return false;
        }
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

long long TcpSocket::receive(void* buffer, std::size_t size, int timeout_ms) {
    if (!valid()) {
        return kError;
    }
    const int ready = poll_one(native(handle_), false, timeout_ms);
    if (ready == 0) {
        return kTimeout;
    }
    if (ready < 0) {
        return kError;
    }
#if defined(_WIN32)
    const int n = ::recv(native(handle_), static_cast<char*>(buffer), static_cast<int>(size), 0);
#else
    ssize_t n = 0;
    do {
        n = ::recv(native(handle_), buffer, size, 0);
    } while (n < 0 && errno == EINTR);
#endif
    if (n < 0) {
        return kError;
    }
    return static_cast<long long>(n);
}

// ---- TcpListener ----

TcpListener::~TcpListener() { close(); }

TcpListener::TcpListener(TcpListener&& other) noexcept
    : handle_(other.handle_), port_(other.port_) {
    other.handle_ = -1;
    other.port_ = 0;
}

TcpListener& TcpListener::operator=(TcpListener&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        port_ = other.port_;
        other.handle_ = -1;
        other.port_ = 0;
    }
    return *this;
}

void TcpListener::close() {
    if (handle_ >= 0) {
        close_native(native(handle_));
        handle_ = -1;
    }
}

TcpListener TcpListener::listen_loopback(std::string& error) {
    ensure_network_started();
    TcpListener result;
    const NativeSocket s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalidNative) {
        error = last_error_text();
        return result;
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = 0;
    if (::inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) != 1) {
        error = "cannot form the loopback address";
        close_native(s);
        return result;
    }
    if (::bind(s, reinterpret_cast<const sockaddr*>(&address),
               static_cast<socklen_t>(sizeof(address))) != 0 ||
        ::listen(s, 8) != 0) {
        error = last_error_text();
        close_native(s);
        return result;
    }
    sockaddr_in bound{};
    socklen_t length = static_cast<socklen_t>(sizeof(bound));
    if (::getsockname(s, reinterpret_cast<sockaddr*>(&bound), &length) != 0) {
        error = last_error_text();
        close_native(s);
        return result;
    }
    result.handle_ = wrap(s);
    // sin_port is big-endian on the wire; read it byte-wise instead of through
    // ntohs, whose macro form trips -Wconversion on some libcs.
    const auto* port_bytes = reinterpret_cast<const unsigned char*>(&bound.sin_port);
    result.port_ = static_cast<int>(port_bytes[0]) * 256 + static_cast<int>(port_bytes[1]);
    return result;
}

TcpSocket TcpListener::accept(int timeout_ms) {
    TcpSocket client;
    if (!valid() || poll_one(native(handle_), false, timeout_ms) <= 0) {
        return client;
    }
    const NativeSocket s = ::accept(native(handle_), nullptr, nullptr);
    if (s != kInvalidNative) {
        suppress_sigpipe(s);
        client.handle_ = wrap(s);
    }
    return client;
}

}  // namespace alphashape::platform
