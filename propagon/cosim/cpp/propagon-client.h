// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT
//
// The other end of a co-simulation with Propagon, for simulators in C++.
// It needs nothing but the standard library and POSIX sockets. The messages
// are described in propagon/cosim/wire.py; Propagon says so when this file is
// older than itself.

#ifndef PROPAGON_CLIENT_H
#define PROPAGON_CLIENT_H

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <complex>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace propagon
{

constexpr double SPEED_OF_LIGHT = 299792458.0; // m/s
constexpr double TWO_PI = 6.283185307179586;

/// A position or a direction.
struct Vec
{
    double x = 0, y = 0, z = 0;

    Vec operator-(const Vec& o) const
    {
        return {x - o.x, y - o.y, z - o.z};
    }

    double operator*(const Vec& o) const
    {
        return x * o.x + y * o.y + z * o.z;
    }

    double length() const
    {
        return std::sqrt(*this * *this);
    }
};

/// Two nodes, by numbers that stay the same, and where they are now.
struct Link
{
    uint32_t a, b;
    Vec atA, atB;
};

/// Between isotropic antennas with vertical polarization.
struct Gain
{
    double db;    ///< minus infinity: nothing arrives
    double delay; ///< of the first path (s)
};

/// A ray from the first node of a link to the second.
struct Ray
{
    /// Field transfer, with the phase of the carrier. Rows: theta and phi of
    /// the arrival, columns: theta and phi of the departure.
    std::complex<double> a[2][2];
    double delay;     ///< s
    Vec dod;          ///< direction in which it leaves the first node
    Vec doa;          ///< direction from which it reaches the second node
    double doppler;   ///< by things that move on the way (Hz)
    uint32_t cluster; ///< rays with the same number belong together
};

/// What has become of a packet.
struct Event
{
    enum What
    {
        ARRIVED = 0,
        MARKED = 1, ///< arrived, with a mark for congestion (ECN)
        DROPPED = 2
    };

    uint64_t number; ///< as Client::send gave it
    double time;     ///< s
    double delay;    ///< s
    uint32_t user;
    bool uplink;
    What what;
};

/// How a phone is.
struct State
{
    int32_t cell;  ///< -1: no connection
    double rsrp;   ///< dBm
    double sinr;   ///< dB
};

/// An IPv4 packet with a UDP datagram of `size` zeros, for simulators whose
/// packets have no bytes. `number` tells the packets of a node apart; `tos`:
/// class of service and mark for congestion. Propagon only looks at the
/// header, and at the length.
inline std::vector<uint8_t> udpPacket(uint32_t source,
                                      uint16_t sourcePort,
                                      uint32_t destination,
                                      uint16_t destinationPort,
                                      uint16_t size,
                                      uint16_t number,
                                      uint8_t tos = 0)
{
    if (size > 65535 - 28)
    {
        throw std::runtime_error("a datagram has 65507 bytes at most");
    }
    std::vector<uint8_t> p(28 + size, 0);
    const auto put = [&p](size_t at, uint32_t x, size_t bytes) {
        for (size_t i = 0; i < bytes; ++i)
        {
            p[at + i] = x >> 8 * (bytes - 1 - i) & 255;
        }
    };
    const auto check = [&p](size_t from, size_t to, uint32_t sum) {
        for (size_t i = from; i < to; ++i)
        {
            sum += uint32_t{p[i]} << (i % 2 ? 0 : 8);
        }
        while (sum >> 16)
        {
            sum = (sum & 65535) + (sum >> 16);
        }
        return ~sum & 65535;
    };
    put(0, 0x4500u | tos, 2);
    put(2, 28u + size, 2);
    put(4, number, 2);
    put(6, 0x4000, 2); // not to be fragmented
    put(8, 64 << 8 | 17, 2);
    put(12, source, 4);
    put(16, destination, 4);
    put(10, check(0, 20, 0), 2);
    put(20, sourcePort, 2);
    put(22, destinationPort, 2);
    put(24, 8u + size, 2);
    const uint32_t sum = check(12, 28, 17u + 8u + size);
    put(26, sum ? sum : 65535, 2);
    return p;
}

/// A connection to Propagon. All methods throw std::runtime_error when
/// something goes wrong on either side.
class Client
{
  public:
    /// `name`: of this simulator; `address`: host and port, by default from
    /// the environment variable PROPAGON_COSIM.
    explicit Client(const std::string& name, std::string address = "")
    {
        const uint16_t one = 1;
        if (*reinterpret_cast<const uint8_t*>(&one) != 1)
        {
            throw std::runtime_error("Propagon's messages need a little-endian computer");
        }
        if (address.empty())
        {
            const char* env = std::getenv("PROPAGON_COSIM");
            if (!env)
            {
                throw std::runtime_error("PROPAGON_COSIM is not set: start this simulation with "
                                         "propagon.cosim.CoSimulation.run");
            }
            address = env;
        }
        connect(address);
        Out o;
        o.add<uint32_t>(0x4F434750).add<uint16_t>(1).text(name);
        In i(ask(HELLO, o.bytes));
        i.get<uint16_t>();
        version = i.text();
        const auto what = i.get<uint8_t>();
        hasChannel = what & 1;
        hasNetwork = what & 2;
        wantsPositions = what & 4;
        fc = i.get<double>();
        step = i.get<double>();
        period = i.get<double>();
        slot = i.get<double>();
        duration = i.get<double>();
        users = i.get<uint32_t>();
        cells = i.get<uint32_t>();
        flows.resize(i.get<uint16_t>());
        for (auto& f : flows)
        {
            f = i.text();
        }
    }

    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;

    ~Client()
    {
        if (m_socket >= 0)
        {
            ::close(m_socket);
        }
    }

    std::string version;            ///< of Propagon
    bool hasChannel = false;        ///< can it be asked for gains and rays?
    bool hasNetwork = false;        ///< does it carry packets?
    bool wantsPositions = false;    ///< does the network ask where the phones are?
    double fc = 0;                  ///< carrier frequency of the channel (Hz)
    double step = 0;                ///< m, see Memory
    double period = 0;              ///< s, see Memory
    double slot = 0;                ///< length of a slot of the network (s)
    double duration = 0;            ///< longest time that the network simulates (s)
    uint32_t users = 0;             ///< phones in the network
    uint32_t cells = 0;             ///< cells in the network
    std::vector<std::string> flows; ///< names of the flows of the network

    /// The gains of some links. `frequency`: carrier (Hz), 0: that of the channel.
    std::vector<Gain> gains(const std::vector<Link>& links, double time, double frequency = 0)
    {
        In i(ask(GAINS, linkBody(links, time, frequency)));
        std::vector<Gain> out(links.size());
        for (auto& g : out)
        {
            g.db = i.get<double>();
            g.delay = i.get<double>();
        }
        return out;
    }

    /// The rays of a link.
    std::vector<Ray> rays(const Link& link, double time, double frequency = 0)
    {
        In i(ask(RAYS, linkBody({link}, time, frequency)));
        std::vector<Ray> out(i.get<uint32_t>());
        for (auto& r : out)
        {
            for (auto& row : r.a)
            {
                for (auto& x : row)
                {
                    const double re = i.get<double>();
                    x = {re, i.get<double>()};
                }
            }
            r.delay = i.get<double>();
            r.dod = i.vec();
            r.doa = i.vec();
            r.doppler = i.get<double>();
            r.cluster = i.get<uint32_t>();
        }
        return out;
    }

    /// A packet, from its IP header on, that enters the network at `time`:
    /// at the gateway, or at the phone `user` for the uplink. It goes with
    /// the next advance(). Returns its number.
    uint64_t send(uint32_t user, bool uplink, const uint8_t* data, uint32_t size, double time, uint16_t flow = 0)
    {
        m_packets.add(++m_number).add(time).add(user).add<uint8_t>(uplink).add(flow).add(size);
        m_packets.bytes.append(reinterpret_cast<const char*>(data), size);
        ++m_waiting;
        return m_number;
    }

    /// Where a phone is now; goes with the next advance().
    void place(uint32_t user, const Vec& at)
    {
        m_places[user] = at;
    }

    /// Let the network do everything up to and including `time` and return
    /// when the next call is due, if no packet is sent before.
    double advance(double time, std::vector<Event>& events)
    {
        Out o;
        o.add(time).add(static_cast<uint32_t>(m_places.size()));
        for (const auto& [user, at] : m_places)
        {
            o.add(user).add(at.x).add(at.y).add(at.z);
        }
        o.add(m_waiting);
        o.bytes += m_packets.bytes;
        m_places.clear();
        m_packets.bytes.clear();
        m_waiting = 0;
        In i(ask(ADVANCE, o.bytes));
        const double due = i.get<double>();
        events.resize(i.get<uint32_t>());
        for (auto& e : events)
        {
            e.number = i.get<uint64_t>();
            e.time = i.get<double>();
            e.delay = i.get<double>();
            e.user = i.get<uint32_t>();
            e.uplink = i.get<uint8_t>();
            e.what = static_cast<Event::What>(i.get<uint8_t>());
        }
        return due;
    }

    /// When to call advance() after a packet was sent at `time` while the
    /// call at `next` was due: when the next slot begins, if that is earlier.
    double due(double time, double next) const
    {
        return std::min(next, std::max(std::ceil(time / slot - 1e-6) * slot, time));
    }

    /// How the phones are.
    std::vector<State> state()
    {
        In i(ask(STATE, ""));
        std::vector<State> out(i.get<uint32_t>());
        for (auto& s : out)
        {
            s.cell = i.get<int32_t>();
            s.rsrp = i.get<double>();
            s.sinr = i.get<double>();
        }
        return out;
    }

    /// The simulation is over.
    void close()
    {
        if (m_socket >= 0)
        {
            ask(BYE, "");
            ::close(m_socket);
            m_socket = -1;
        }
    }

  private:
    enum Kind : uint8_t
    {
        HELLO = 1,
        GAINS,
        RAYS,
        ADVANCE,
        STATE,
        BYE,
        ERROR = 255
    };

    struct Out
    {
        std::string bytes;

        template <typename T>
        Out& add(T x)
        {
            bytes.append(reinterpret_cast<const char*>(&x), sizeof x);
            return *this;
        }

        Out& text(const std::string& s)
        {
            const auto n = static_cast<uint16_t>(std::min<size_t>(s.size(), 65535));
            add(n);
            bytes.append(s, 0, n);
            return *this;
        }
    };

    struct In
    {
        std::string bytes;
        size_t at = 0;

        explicit In(std::string b)
            : bytes(std::move(b))
        {
        }

        void need(size_t n) const
        {
            if (bytes.size() - at < n)
            {
                throw std::runtime_error("an answer of Propagon is too short");
            }
        }

        template <typename T>
        T get()
        {
            T x;
            need(sizeof x);
            std::memcpy(&x, bytes.data() + at, sizeof x);
            at += sizeof x;
            return x;
        }

        Vec vec()
        {
            const double x = get<double>();
            const double y = get<double>();
            return {x, y, get<double>()};
        }

        std::string text()
        {
            const auto n = get<uint16_t>();
            need(n);
            at += n;
            return bytes.substr(at - n, n);
        }
    };

    static std::string linkBody(const std::vector<Link>& links, double time, double frequency)
    {
        Out o;
        o.add(time).add(frequency).add(static_cast<uint32_t>(links.size()));
        for (const auto& l : links)
        {
            o.add(l.a).add(l.b);
            for (const auto& v : {l.atA, l.atB})
            {
                o.add(v.x).add(v.y).add(v.z);
            }
        }
        return o.bytes;
    }

    void connect(const std::string& address)
    {
        const auto colon = address.rfind(':');
        if (colon == std::string::npos)
        {
            throw std::runtime_error("the address of Propagon is host:port, not " + address);
        }
        addrinfo hints{};
        addrinfo* found = nullptr;
        hints.ai_socktype = SOCK_STREAM;
        if (getaddrinfo(address.substr(0, colon).c_str(), address.substr(colon + 1).c_str(), &hints, &found))
        {
            throw std::runtime_error("there is no " + address);
        }
        for (auto* p = found; p && m_socket < 0; p = p->ai_next)
        {
            m_socket = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (m_socket >= 0 && ::connect(m_socket, p->ai_addr, p->ai_addrlen))
            {
                ::close(m_socket);
                m_socket = -1;
            }
        }
        freeaddrinfo(found);
        if (m_socket < 0)
        {
            throw std::runtime_error("Propagon does not answer at " + address + "; it works for one run of a simulation");
        }
        const int on = 1;
        setsockopt(m_socket, IPPROTO_TCP, TCP_NODELAY, &on, sizeof on);
    }

    void write(const std::string& bytes)
    {
#ifdef MSG_NOSIGNAL
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;
        std::signal(SIGPIPE, SIG_IGN);
#endif
        for (size_t n = 0; n < bytes.size();)
        {
            const auto k = ::send(m_socket, bytes.data() + n, bytes.size() - n, flags);
            if (k < 0 && errno != EINTR)
            {
                throw std::runtime_error("Propagon has hung up");
            }
            n += k > 0 ? static_cast<size_t>(k) : 0;
        }
    }

    std::string read(size_t size)
    {
        std::string out(size, '\0');
        for (size_t n = 0; n < size;)
        {
            const auto k = ::recv(m_socket, &out[n], size - n, 0);
            if (k == 0 || (k < 0 && errno != EINTR))
            {
                throw std::runtime_error("Propagon has hung up");
            }
            n += k > 0 ? static_cast<size_t>(k) : 0;
        }
        return out;
    }

    std::string ask(Kind kind, const std::string& body)
    {
        if (m_socket < 0)
        {
            throw std::runtime_error("the co-simulation has ended");
        }
        Out o;
        o.add(static_cast<uint32_t>(body.size() + 1)).add<uint8_t>(kind);
        write(o.bytes + body);
        In head(read(5));
        const auto n = head.get<uint32_t>();
        const auto got = head.get<uint8_t>();
        if (n == 0)
        {
            throw std::runtime_error("this is not an answer of Propagon");
        }
        std::string answer = read(n - 1);
        if (got == ERROR)
        {
            throw std::runtime_error("Propagon: " + In(answer).text());
        }
        if (got != kind)
        {
            throw std::runtime_error("Propagon gave an answer to another question");
        }
        return answer;
    }

    int m_socket = -1;
    uint64_t m_number = 0;
    uint32_t m_waiting = 0;
    Out m_packets;
    std::map<uint32_t, Vec> m_places;
};

/// Asks Propagon for a channel only when it has to: an answer holds until the
/// two nodes have moved more than Client::step together, or for
/// Client::period. In between the rays turn with the motion of the nodes.
class Memory
{
  public:
    /// `where`: the positions of all nodes that take part, as far as they are
    /// known; what one of them receives is then asked for together with all others.
    explicit Memory(Client& client, std::function<std::map<uint32_t, Vec>()> where = nullptr)
        : m_client(client),
          m_where(std::move(where))
    {
    }

    /// Gain and delay of a link; between two radios of one node 0 dB.
    Gain gain(const Link& link, double time, double frequency = 0)
    {
        if (link.a == link.b)
        {
            return {0.0, 0.0};
        }
        const auto key = keyOf(link, frequency);
        auto it = m_gains.find(key);
        if (it == m_gains.end() || !holds(it->second, link, time))
        {
            std::vector<Link> links{ordered(link)};
            const auto all = m_where ? m_where() : std::map<uint32_t, Vec>();
            for (const auto& [id, at] : all)
            {
                const Link other{link.a, id, link.atA, at};
                const auto known = m_gains.find(keyOf(other, frequency));
                if (id != link.a && id != link.b && (known == m_gains.end() || !holds(known->second, other, time)))
                {
                    links.push_back(ordered(other));
                }
            }
            const auto got = m_client.gains(links, time, frequency);
            for (size_t i = 0; i < links.size(); ++i)
            {
                m_gains[keyOf(links[i], frequency)] = {links[i], time, got[i]};
            }
            it = m_gains.find(key);
        }
        return it->second.value;
    }

    /// The rays of a link as it is now, from the node with the lower number to
    /// the other one.
    std::vector<Ray> rays(const Link& given, double time, double frequency = 0)
    {
        if (given.a == given.b)
        {
            return {Ray{{{1.0, 0.0}, {0.0, 1.0}}, 0.0, {1, 0, 0}, {-1, 0, 0}, 0.0, 0}};
        }
        const Link link = ordered(given);
        auto& entry = m_rays[keyOf(link, frequency)];
        if (!holds(entry, link, time))
        {
            entry = {link, time, m_client.rays(link, time, frequency)};
        }
        auto out = entry.value;
        const double f = frequency > 0 ? frequency : m_client.fc;
        const Vec da = link.atA - entry.link.atA;
        const Vec db = link.atB - entry.link.atB;
        for (auto& r : out)
        {
            const double later = -(r.dod * da + r.doa * db) / SPEED_OF_LIGHT;
            const auto turn = std::polar(1.0, TWO_PI * (r.doppler * (time - entry.time) - f * later));
            r.delay += later;
            for (auto& row : r.a)
            {
                row[0] *= turn;
                row[1] *= turn;
            }
        }
        return out;
    }

  private:
    template <typename T>
    struct Entry
    {
        Link link{};
        double time = -std::numeric_limits<double>::infinity();
        T value{};
    };

    using Key = std::tuple<uint32_t, uint32_t, double>;

    static Link ordered(const Link& l)
    {
        return l.a <= l.b ? l : Link{l.b, l.a, l.atB, l.atA};
    }

    static Key keyOf(const Link& l, double frequency)
    {
        return {std::min(l.a, l.b), std::max(l.a, l.b), frequency};
    }

    template <typename T>
    bool holds(const Entry<T>& e, const Link& given, double time) const
    {
        const Link l = ordered(given);
        return time - e.time < m_client.period &&
               (l.atA - e.link.atA).length() + (l.atB - e.link.atB).length() <= m_client.step;
    }

    Client& m_client;
    std::function<std::map<uint32_t, Vec>()> m_where;
    std::map<Key, Entry<Gain>> m_gains;
    std::map<Key, Entry<std::vector<Ray>>> m_rays;
};

} // namespace propagon

#endif // PROPAGON_CLIENT_H
