// Copyright (c) 2026 JuliaSpace LLC
// SPDX-License-Identifier: MIT

#include "propagon-partner.h"

#include "ns3/fatal-error.h"
#include "ns3/node.h"

namespace ns3
{

namespace
{

propagon::Vec
At(Ptr<const MobilityModel> m)
{
    const auto p = m->GetPosition();
    return {p.x, p.y, p.z};
}

} // namespace

PropagonPartner&
PropagonPartner::Get()
{
    static PropagonPartner partner;
    return partner;
}

PropagonPartner::PropagonPartner()
{
    m_client = Ask([] { return std::make_unique<propagon::Client>("ns-3"); });
    m_memory = std::make_unique<propagon::Memory>(*m_client, [this] {
        std::map<uint32_t, propagon::Vec> out;
        for (const auto& [number, m] : m_nodes)
        {
            out[number] = At(m);
        }
        return out;
    });
    Simulator::ScheduleDestroy(&PropagonPartner::End, this);
}

void
PropagonPartner::Fail(const std::string& why)
{
    NS_FATAL_ERROR(why);
}

propagon::Client&
PropagonPartner::Client()
{
    return *m_client;
}

uint32_t
PropagonPartner::Number(Ptr<const MobilityModel> m)
{
    const auto known = m_numbers.find(PeekPointer(m));
    if (known != m_numbers.end())
    {
        return known->second;
    }
    const auto node = m->GetObject<Node>();
    // a mobility model without a node gets a number that no node has
    const uint32_t n = node ? node->GetId() : 0x80000000U + static_cast<uint32_t>(m_numbers.size());
    return m_numbers[PeekPointer(m)] = n;
}

propagon::Link
PropagonPartner::Link(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b)
{
    const propagon::Link link{Number(a), Number(b), At(a), At(b)};
    m_nodes[link.a] = a;
    m_nodes[link.b] = b;
    return link;
}

propagon::Gain
PropagonPartner::Gain(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b, double frequency)
{
    return Ask([&] { return m_memory->gain(Link(a, b), Simulator::Now().GetSeconds(), frequency); });
}

std::vector<propagon::Ray>
PropagonPartner::Rays(Ptr<const MobilityModel> a, Ptr<const MobilityModel> b, double frequency)
{
    const auto link = Link(a, b);
    auto rays = Ask([&] { return m_memory->rays(link, Simulator::Now().GetSeconds(), frequency); });
    if (link.a > link.b) // from b to a, and we want the other way
    {
        for (auto& r : rays)
        {
            std::swap(r.a[0][1], r.a[1][0]);
            std::swap(r.dod, r.doa);
        }
    }
    return rays;
}

void
PropagonPartner::AtEnd(Callback<void> last)
{
    m_last.push_back(last);
}

void
PropagonPartner::End()
{
    for (auto& last : m_last)
    {
        last();
    }
    m_last.clear();
    m_nodes.clear();
    m_numbers.clear();
    Ask([this] { m_client->close(); });
}

} // namespace ns3
