// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT
//
// A small simulator that leads Propagon. A server sends every phone a packet
// every 5 ms, the phones answer, and the first phone listens to a beacon.
//
//   c++ -std=c++17 -O2 example.cc -o example
//   propagon cosim run setup.py -- ./example
//
// with a setup.py such as
//
//   from propagon.cosim import StatisticalChannel
//   from propagon.stack import ProtocolBench
//   channel = StatisticalChannel("UMi", fc=3.5e9)
//   network = ProtocolBench(n_users=2, duration=1.0)

#include "propagon-client.h"

#include <algorithm>
#include <cstdio>
#include <map>

int
main()
try
{
    propagon::Client client("example");
    const uint32_t server = 0xC6120001; // 198.18.0.1
    const uint32_t phones = 0x0A2D0002; // 10.45.0.2 is the first one

    // What happens next: times in s, and what to do then. Every simulator has
    // such a list; the next exchange with Propagon is one of its events.
    enum What
    {
        SEND,
        BEACON
    };
    std::multimap<double, What> todo{{0.001, SEND}, {0.0, BEACON}};
    double exchange = 0;
    uint16_t number = 0;
    std::vector<propagon::Event> events;
    const auto send = [&](uint32_t phone, bool uplink, double now) {
        const auto p = uplink ? propagon::udpPacket(phones + phone, 7, server, 4000, 60, ++number)
                              : propagon::udpPacket(server, 4000, phones + phone, 7, 1000, ++number);
        client.send(phone, uplink, p.data(), static_cast<uint32_t>(p.size()), now);
        exchange = client.due(now, exchange); // the network starts to work on it in its next slot
    };

    const double end = client.duration;
    for (double now = 0; now < end;)
    {
        now = std::min({exchange, todo.begin()->first, end});
        if (now == exchange || now == end)
        {
            // Propagon does everything up to now, and says when to come back
            exchange = client.advance(now, events);
            for (const auto& e : events)
            {
                std::printf("%.9f %s phone %u: %.3f ms%s\n",
                            e.time,
                            e.uplink ? "from" : "to",
                            e.user,
                            1e3 * e.delay,
                            e.what == propagon::Event::DROPPED ? ", lost" : "");
                if (!e.uplink && e.what != propagon::Event::DROPPED && now < end)
                {
                    send(e.user, true, now);
                }
            }
            continue;
        }
        const auto what = todo.begin()->second;
        todo.erase(todo.begin());
        if (what == SEND)
        {
            for (uint32_t phone = 0; phone < client.users; ++phone)
            {
                send(phone, false, now);
            }
            todo.emplace(now + 0.005, SEND);
        }
        else
        {
            if (client.hasChannel)
            {
                // node 0 is the beacon, node 1 a phone that walks away from it
                const propagon::Link link{0, 1, {0, 0, 10}, {20 + 1.5 * now, 5, 1.5}};
                const auto g = client.gains({link}, now)[0];
                std::printf("%.9f beacon: %.3f dB after %.3f us, %zu rays\n",
                            now,
                            g.db,
                            1e6 * g.delay,
                            client.rays(link, now).size());
            }
            todo.emplace(now + 0.1, BEACON);
        }
    }
    client.close();
}
catch (const std::exception& e)
{
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
