#pragma once

// Plain TCP sockets (WP-15.7): the small piece of the operating system the HTTP
// client in utils/http needs, plus a loopback listener so tests can run a real
// server without leaving the machine. Blocking calls with explicit timeouts; no
// TLS (a https URL is the HTTP client's business to refuse).
//
// POSIX: BSD sockets with poll(). Windows: Winsock2 with WSAPoll(); the library
// is started on first use and never torn down.

#include <cstddef>
#include <cstdint>
#include <string>

namespace alphashape::platform {

/// One connected stream. Move-only; the destructor closes it.
class TcpSocket {
public:
    TcpSocket() = default;
    ~TcpSocket();
    TcpSocket(const TcpSocket&) = delete;
    TcpSocket& operator=(const TcpSocket&) = delete;
    TcpSocket(TcpSocket&& other) noexcept;
    TcpSocket& operator=(TcpSocket&& other) noexcept;

    /// Connects to host:port within `timeout_ms`. On failure the socket is not
    /// valid() and `error` says why.
    static TcpSocket connect(const std::string& host, int port, int timeout_ms,
                             std::string& error);

    bool valid() const { return handle_ >= 0; }

    /// Sends every byte or returns false.
    bool send_all(const void* data, std::size_t size);

    /// Receive result codes beyond a positive byte count.
    static constexpr long long kEof = 0;
    static constexpr long long kError = -1;
    static constexpr long long kTimeout = -2;

    /// Waits up to `timeout_ms` for data. Returns the byte count (> 0), kEof when
    /// the peer closed, kTimeout when nothing arrived, kError on a socket error.
    long long receive(void* buffer, std::size_t size, int timeout_ms);

    void close();

private:
    friend class TcpListener;
    std::int64_t handle_ = -1;
};

/// A listening socket bound to the loopback interface.
class TcpListener {
public:
    TcpListener() = default;
    ~TcpListener();
    TcpListener(const TcpListener&) = delete;
    TcpListener& operator=(const TcpListener&) = delete;
    TcpListener(TcpListener&& other) noexcept;
    TcpListener& operator=(TcpListener&& other) noexcept;

    /// Listens on 127.0.0.1 on a port the system picks. On failure the listener
    /// is not valid() and `error` says why.
    static TcpListener listen_loopback(std::string& error);

    bool valid() const { return handle_ >= 0; }
    int port() const { return port_; }

    /// Waits up to `timeout_ms` for a client; returns an invalid socket on timeout.
    TcpSocket accept(int timeout_ms);

    void close();

private:
    std::int64_t handle_ = -1;
    int port_ = 0;
};

}  // namespace alphashape::platform
